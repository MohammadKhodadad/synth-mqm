"""Offline assembly over bounded, pinned bilingual sources."""

import json
import os
import sqlite3
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from functools import cache
from hashlib import file_digest, sha256
from itertools import accumulate, groupby, islice
from pathlib import Path
from uuid import uuid4

from .pairwise_adapters import (
    LIMITATIONS,
    Unit,
    blocks_text,
    excluded_file,
    normalize_file,
    pair_order,
    pairs_for,
    round_robin,
)
from .pairwise_embeddings import MiniLM
from .pairwise_pipeline import KINDS, verify
from .pairwise_profile import ENGLISH_WORD

TIERS = ("short", "medium", "long")
TOPICAL_DEFAULTS = {
    "pool_per_source": 10000, "batch_size": 16, "max_members": 96, "min_similarity": 0.60, "max_neighbors_per_seed": 128,
}
TOPICAL_MODEL_DIR = Path("models/multilingual-minilm")
TOPICAL_SEPARATOR = "\n\n[TOPICAL_BUNDLE_BOUNDARY]\n\n"
TOPICAL_MAX_SIDE_CHARS = 16000
CJK = {"zh", "ja", "ko"}
CJK_RANGES = (
    (0x1100, 0x11FF), (0x3041, 0x3096), (0x309D, 0x309F), (0x30A1, 0x30FA), (0x30FD, 0x30FF),
    (0x3131, 0x318E), (0x31F0, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA960, 0xA97F),
    (0xAC00, 0xD7FF), (0xF900, 0xFAFF), (0xFF66, 0xFF9D), (0x20000, 0x2FA1F), (0x30000, 0x323AF),
)
LENGTH_POLICY = {
    "thresholds": {"short": [1, 499], "medium": [500, 999], "long": [1000, None]},
    "english_words": "Use the English side if present. Count Unicode alphanumeric tokens, allowing internal "
                     "apostrophes and hyphens; NFC and collapsed whitespace on both sides.",
    "non_cjk_word_tokens": "Without English, use the alphabetically first non-CJK language, if any, with the "
                           "same Unicode tokenization. These are not English words.",
    "cjk_units": "For two CJK languages, count Han, kana and Hangul letter code points on the alphabetically "
                 "first side. These are not words.",
    "secondary_thresholds": "Report >=3000 separately by count unit; only english_words means >=3000 English words.",
}


def counting_side(langs):
    if "en" in langs:
        return langs.index("en"), "english_words"
    side = next((lang for lang in sorted(langs) if lang not in CJK), None)
    return (langs.index(side), "non_cjk_word_tokens") if side else (langs.index(min(langs)), "cjk_units")


def count_units(text, metric):
    if metric == "cjk_units":
        return sum(char.isalpha() and any(start <= ord(char) <= stop for start, stop in CJK_RANGES) for char in text)
    return sum(1 for _ in ENGLISH_WORD.finditer(text))


def tier_for(length):
    return "long" if length >= 1000 else "medium" if length >= 500 else "short"


def merged_units(langs, roles, evidence, runs, work, detail, *, exclude_span=None):
    side, metric = counting_side(langs)
    # One window per tier per row/pair; for long, try >=3000 before >=1000.
    lengths = [(blocks, [0, *accumulate(count_units(block.texts[side], metric) for block in blocks)])
               for blocks in runs if len(blocks) >= 2]
    for lower_options, upper in (((1,), 499), ((500,), 999), ((3000, 1000), None)):
        match = None
        for lower in lower_options:
            for blocks, prefix in lengths:
                for start in range(len(blocks) - 1):
                    end = bisect_left(prefix, prefix[start] + lower, lo=start + 2)
                    if end < len(prefix) and (upper is None or prefix[end] - prefix[start] <= upper):
                        window = blocks[start:end]
                        # A complete page already has its own native candidate.
                        if exclude_span and (
                            window[0].spans[0][0], window[-1].spans[0][1],
                            window[0].spans[1][0], window[-1].spans[1][1],
                        ) == exclude_span:
                            continue
                        match = window
                        break
                if match:
                    break
            if match:
                yield Unit(langs, roles, blocks_text(match), "excerpt", evidence, match, work, detail, True)
                break


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def fingerprint(value):
    return sha256(encode(value).encode("utf-8")).hexdigest()


def record(file, location, unit):
    side, metric = counting_side(unit.langs)
    length = count_units(unit.texts[side], metric)
    if not length:
        return None
    content = sorted(zip(unit.langs, unit.texts, strict=True))
    pair = "-".join(pair_order(unit.langs))
    group = [file.kind, pair]
    constituents = [block.metadata() for block in unit.constituents]
    work = fingerprint((file.kind, unit.work)) if unit.work is not None else None
    detail = unit.detail or {}
    identity = None
    if work:
        spans = [item["spans"] for item in constituents]
        if file.kind == "par3":
            identity = fingerprint((group, work, detail["paragraph_id"]))
        elif file.kind == "multi_eurlex":
            identity = fingerprint((group, work, unit.origin, [item["key"] for item in constituents]))
        elif spans:
            extent = [(start, end) for (start, _), (_, end) in zip(spans[0], spans[-1], strict=True)]
            identity = fingerprint((group, work, unit.origin, extent))
    row = {
        "id": fingerprint((group, content)),
        "source": file.kind, "pair": pair, "tier": tier_for(length), "split": "train",
        "origin": unit.origin, "merged": unit.merged, "alignment_evidence": unit.evidence,
        "sides": [{"language": lang, "role": role, "text": text}
                  for lang, role, text in zip(unit.langs, unit.roles, unit.texts, strict=True)],
        "length": {"side": unit.langs[side], "unit": metric, "count": length},
        "provenance": {
            "repo": file.repo, "revision": file.revision, "path": file.path, "raw_location": location,
            "work_fingerprint": work, "source_detail": detail,
            "constituents": constituents,
        },
    }
    return row, identity


def bucket(topical=False):
    kinds = ("native", "merged", "topical_bundle") if topical else ("native", "merged")
    return {
        "candidates": dict.fromkeys(kinds, 0),
        "candidate_ge_3000_by_unit": Counter(),
        "selected": dict.fromkeys(kinds, 0),
        "selected_ge_3000_by_unit": {kind: Counter() for kind in kinds},
        "selected_by_origin": Counter(), "selected_by_unit": Counter(), "selected_by_alignment_evidence": Counter(),
        "deduplicated": dict.fromkeys(kinds, 0), "not_selected_cap": dict.fromkeys(kinds, 0),
    }


def candidate_kind(row):
    return "topical_bundle" if row["origin"] == "topical_bundle" else "merged" if row["merged"] else "native"


class Selection:
    def __init__(self, files, limits, target):
        self.limits = limits
        self.target = target
        self.sha = sha256()
        topical = "topical" in limits
        self.groups = {file.kind: {tier: bucket(topical) for tier in TIERS} for file in files if not excluded_file(file)}
        self.pairs = defaultdict(lambda: {tier: bucket(topical) for tier in TIERS})
        self.work_sets = defaultdict(set)
        self.topical = defaultdict(lambda: {
            "pool": 0, "pool_reached_cap": False, "embedded": 0, "tested_seeds": Counter(), "tested_neighbors": Counter(),
            "truncated_seeds": Counter(), "omitted_neighbors": Counter(),
        })
        self.similarity = defaultdict(Counter)
        self.exhausted = defaultdict(set)
        self.ids = set()
        self.identities = set()
        for file in files:
            if not excluded_file(file):
                for pair in pairs_for(file):
                    self.pairs[file.kind, "-".join(pair_order(pair))]

    def buckets(self, row):
        return (self.groups[row["source"]][row["tier"]], self.pairs[row["source"], row["pair"]][row["tier"]])

    def cap(self, source, tier):
        return self.limits.get("targets_by_source", {}).get(source, {}).get(tier, self.limits["cap_per_source_tier"])

    def deficit(self, source, tier):
        return self.cap(source, tier) - sum(self.groups[source][tier]["selected"].values())

    def observe(self, row):
        kind = candidate_kind(row)
        for info in self.buckets(row):
            info["candidates"][kind] += 1
            if row["length"]["count"] >= 3000:
                info["candidate_ge_3000_by_unit"][row["length"]["unit"]] += 1

    def select(self, row, identity):
        kind = candidate_kind(row)
        group, pair = self.buckets(row)
        source, lp, tier = (row[key] for key in ("source", "pair", "tier"))
        if row["id"] in self.ids or identity in self.identities:
            for info in (group, pair):
                info["deduplicated"][kind] += 1
            return False
        if not self.deficit(source, tier):
            for info in (group, pair):
                info["not_selected_cap"][kind] += 1
            return False
        self.ids.add(row["id"])
        if identity is not None:
            self.identities.add(identity)
        unit = row["length"]["unit"]
        if kind == "topical_bundle":
            members = row["provenance"]["members"]
            works = {item["provenance"]["work_fingerprint"] for item in members}
            scores = [item["similarity_to_seed"] for item in members[1:]]
            for key in ((source, tier), (source, lp, tier)):
                stats = self.similarity[key]
                stats["links"] += len(scores)
                stats["sum"] += sum(scores)
                stats["max"] = max(stats.get("max", -1), *scores)
        else:
            works = {row["provenance"]["work_fingerprint"]}
        for key in ((source,), (source, tier), (source, lp, tier)):
            self.work_sets[key].update(works - {None})
        for info in (group, pair):
            info["selected"][kind] += 1
            info["selected_by_origin"][row["origin"]] += 1
            info["selected_by_alignment_evidence"][row["alignment_evidence"]] += 1
            info["selected_by_unit"][unit] += 1
            if row["length"]["count"] >= 3000:
                info["selected_ge_3000_by_unit"][kind][unit] += 1
        line = (encode(row) + "\n").encode("utf-8")
        self.target.write(line)
        self.sha.update(line)
        return True

    def report_similarity(self, key, info):
        scores = self.similarity[key]
        if scores:
            info["selected_seed_member_similarity"] = {
                "links": scores["links"], "max": scores["max"], "mean": round(scores["sum"] / scores["links"], 6),
            }

    def report(self):
        result = {}
        for source, tiers in self.groups.items():
            total = 0
            for tier, info in tiers.items():
                count = sum(info["selected"].values())
                total += count
                cap = self.cap(source, tier)
                info.update(target=cap, selected_total=count, shortfall=cap - count,
                            selected_distinct_known_works=len(self.work_sets[source, tier]))
                if "topical" in self.limits and tier != "short":
                    info["topical_pool_exhausted_with_shortfall"] = tier in self.exhausted[source]
                    info["topical_neighbor_budget_truncated"] = bool(self.topical[source]["truncated_seeds"][tier])
                    self.report_similarity((source, tier), info)
            pairs = {pair: details for (kind, pair), details in self.pairs.items() if kind == source}
            for pair, details in pairs.items():
                for tier, info in details.items():
                    info.update(selected_total=sum(info["selected"].values()),
                                selected_distinct_known_works=len(self.work_sets[source, pair, tier]))
                    if "topical" in self.limits:
                        self.report_similarity((source, pair, tier), info)
            result[source] = {"tiers": tiers, "pairs": pairs, "selected_total": total,
                              "selected_distinct_known_works": len(self.work_sets[source,])}
            if "topical" in self.limits:
                result[source]["topical_search"] = self.topical[source]
        return result


def assembly_limits(config, profile_limits):
    override = config.get("clean_merge", {})
    limits = {key: profile_limits[key] for key in (
        "rows_per_file", "parquet_row_groups", "parquet_batch_size", "json_line_bytes", "par3_human_versions_per_row",
    )} | {"cap_per_source_tier": 1000}
    special = {"rows_per_file_by_source", "targets_by_source", "topical"}
    if not isinstance(override, dict) or override.keys() - (limits.keys() | special):
        raise ValueError("unknown clean_merge limit")
    limits.update({key: value for key, value in override.items() if key not in special})
    if any(type(value) is not int or value < 1 for value in limits.values()):
        raise ValueError("clean_merge limits must be positive integers")
    for key in ("rows_per_file_by_source", "targets_by_source"):
        if key not in override:
            continue
        mapping = override[key]
        if not isinstance(mapping, dict) or mapping.keys() - KINDS:
            raise ValueError(f"clean_merge {key} must map known source kinds")
        for value in mapping.values():
            if key == "targets_by_source":
                if not isinstance(value, dict) or value.keys() - set(TIERS) or not value:
                    raise ValueError("clean_merge targets_by_source requires a mapping of length tier targets")
                values = value.values()
            else:
                values = (value,)
            if any(type(n) is not int or n < 1 for n in values):
                raise ValueError(f"clean_merge {key} requires positive integer limits")
        limits[key] = mapping
    if "topical" in override:
        topical = override["topical"]
        if not isinstance(topical, dict) or topical.keys() - (TOPICAL_DEFAULTS.keys() | {"model_dir"}):
            raise ValueError("unknown clean_merge topical setting")
        settings = TOPICAL_DEFAULTS | topical
        for key, lower, upper in (("pool_per_source", 2, 20000), ("batch_size", 1, 128), ("max_members", 2, 128),
                                  ("max_neighbors_per_seed", 1, 512)):
            if type(settings[key]) is not int or not lower <= settings[key] <= upper:
                raise ValueError(f"clean_merge topical {key} must be an integer from {lower} to {upper}")
        value = settings["min_similarity"]
        if type(value) not in {int, float} or not 0 < value <= 1:
            raise ValueError("clean_merge topical min_similarity must be greater than 0 and at most 1")
        if "model_dir" in settings and (not isinstance(settings["model_dir"], str) or not settings["model_dir"].strip()):
            raise ValueError("clean_merge topical model_dir must be a non-empty path")
        limits["topical"] = settings
    return limits


def file_candidates(file, root, limits, entry):
    if excluded_file(file):
        entry["rows_sampled"] = 0
        return
    scan_limit = limits.get("rows_per_file_by_source", {}).get(file.kind, limits["rows_per_file"])
    limits = limits | {"rows_per_file": scan_limit}
    if "rows_per_file_by_source" in limits:
        entry["rows_per_file_limit"] = scan_limit
    for location, unit in normalize_file(file, file.local(root), limits, entry, merged_units, count_units):
        candidate = record(file, location, unit)
        if candidate is None:
            entry["screened_out"]["zero_length_counting_units"] += 1
        else:
            yield candidate


def source_candidates(files, inputs, root, limits):
    numbered = zip(files, inputs, strict=True)
    for _, source in groupby(numbered, key=lambda item: item[0].kind):
        with ExitStack() as stack:
            streams = [stack.enter_context(closing(file_candidates(file, root, limits, entry))) for file, entry in source]
            yield from round_robin(streams)


def replay_lanes(spool, selection):
    def lane(source, tier, pair, merged):
        with closing(spool.execute(
            "SELECT payload FROM candidates WHERE merged=? AND source=? AND tier=? AND pair=? ORDER BY position",
            (merged, source, tier, pair),
        )) as rows:
            for (payload,) in rows:
                if selection.select(*json.loads(payload)):
                    yield None

    for merged in (0, 1):
        for source in selection.groups:
            pairs = sorted(pair for kind, pair in selection.pairs if kind == source)
            for tier in reversed(TIERS):
                with ExitStack() as stack:
                    streams = [stack.enter_context(closing(lane(source, tier, pair, merged))) for pair in pairs]
                    for _ in round_robin(streams):
                        pass


def raw_key(row):
    info = row["provenance"]
    return info["repo"], info["revision"], info["path"], encode(info["raw_location"])


def topical_pool(spool, source, pairs, cap):
    def lane(pair):
        seen_ids, seen_raw = set(), set()
        with closing(spool.execute(
            """SELECT payload FROM candidates WHERE merged=0 AND tier!='long' AND source=? AND pair=?
               ORDER BY position""",
            (source, pair),
        )) as cursor:
            for (payload,) in cursor:
                row, identity = json.loads(payload)
                raw = raw_key(row)
                if (row["split"] != "train" or row["id"] in seen_ids or raw in seen_raw
                        or any(len(side["text"]) > TOPICAL_MAX_SIDE_CHARS for side in row["sides"])):
                    continue
                seen_ids.add(row["id"])
                seen_raw.add(raw)
                yield row, identity, raw

    groups = defaultdict(list)
    with ExitStack() as stack:
        streams = [stack.enter_context(closing(lane(pair))) for pair in pairs]
        for row, identity, raw in islice(round_robin(streams), cap):
            key = (row["pair"], row["source"], row["split"], *raw[:2],
                   tuple((side["language"], side["role"]) for side in row["sides"]))
            groups[key].append((row, identity, raw))
    return groups


def topical_record(members, scores):
    first = members[0]
    texts = ["", ""]
    entries = []
    for member, score in zip(members, scores, strict=True):
        offsets = []
        for side, info in enumerate(member["sides"]):
            if texts[side]:
                texts[side] += TOPICAL_SEPARATOR
            start = len(texts[side])
            texts[side] += info["text"]
            offsets.append((start, len(texts[side])))
        entries.append({
            "id": member["id"], "origin": member["origin"], "alignment_evidence": member["alignment_evidence"],
            "similarity_to_seed": score, "output_char_spans": offsets, "provenance": member["provenance"],
        })
    length = first["length"] | {"count": sum(member["length"]["count"] for member in members)}
    sides = [info | {"text": text} for info, text in zip(first["sides"], texts, strict=True)]
    return {
        "id": fingerprint(([first["source"], first["pair"]], sorted((side["language"], side["text"]) for side in sides))),
        "source": first["source"], "pair": first["pair"], "tier": tier_for(length["count"]), "split": first["split"],
        "origin": "topical_bundle", "merged": False, "alignment_evidence": "independent_bitext_members_topical_only",
        "sides": sides, "length": length,
        "provenance": {
            "work_fingerprint": None, "members": entries, "separator": TOPICAL_SEPARATOR,
            "embedding_side": {key: first["sides"][0][key] for key in ("language", "role")},
        },
    }


def top_neighbors(scores, active, seed, threshold, cap):
    import numpy as np

    eligible = np.flatnonzero(active & (scores >= threshold))
    eligible = eligible[eligible != seed]
    omitted = max(0, len(eligible) - cap)
    if omitted:
        values = scores[eligible]
        cutoff = np.partition(values, omitted)[omitted]
        higher = eligible[values > cutoff]
        tied = eligible[values == cutoff][:cap - len(higher)]
        eligible = np.sort(np.concatenate((higher, tied)))
    return eligible[np.argsort(-scores[eligible], kind="stable")], omitted


def member_keys(row, identity, raw):
    return frozenset(key for key in (row["id"], identity, raw) if key is not None)


def topical_lane(pool, vectors, keys, active, tier, options, stats, near_duplicate):
    import numpy as np

    lower, upper = (1000, None) if tier == "long" else (500, 999)
    batch = options["batch_size"]
    for start in range(0, len(pool), batch):
        if not active[start:start + batch].any():
            continue
        # Fixed-order NumPy reductions avoid a full pool-by-pool matrix.
        matrix = np.clip(np.einsum("ik,jk->ij", vectors[start:start + batch], vectors), -1, 1)
        for seed, scores in enumerate(matrix, start):
            if not active[seed]:
                continue
            stats["tested_seeds"][tier] += 1
            first = pool[seed][0]
            count = first["length"]["count"]
            members, accepted_scores, seen = [first], [None], set(keys[seed])
            works = {first["provenance"]["work_fingerprint"]} - {None}
            neighbors, omitted = top_neighbors(
                scores, active, seed, options["min_similarity"], options["max_neighbors_per_seed"],
            )
            if omitted:
                stats["truncated_seeds"][tier] += 1
                stats["omitted_neighbors"][tier] += omitted
            for idx in neighbors:
                stats["tested_neighbors"][tier] += 1
                if seen & keys[idx]:
                    continue
                candidate = pool[idx][0]
                work = candidate["provenance"]["work_fingerprint"]
                new_count = count + candidate["length"]["count"]
                if (work in works or (upper is not None and new_count > upper)
                        or any(near_duplicate(left["text"], right["text"]) for member in members for left, right in
                               zip(member["sides"], candidate["sides"], strict=True))):
                    continue
                count = new_count
                members.append(candidate)
                accepted_scores.append(round(float(scores[idx]), 6))
                seen.update(keys[idx])
                if work is not None:
                    works.add(work)
                if count >= lower:
                    yield topical_record(members, accepted_scores), seen
                    break
                if len(members) >= options["max_members"]:
                    break


def duplicate_checker():
    import numpy as np

    # Only pooled texts enter this per-source cache (at most two sides per candidate).
    @cache
    def signature(text):
        folded = text.casefold()
        codepoints = [ord(c) for c in folded if c.isalnum()]
        if len(codepoints) > 512:
            codepoints = codepoints[:256] + codepoints[-256:]
        grams = {(a << 42) | (b << 21) | c for a, b, c in zip(codepoints, codepoints[1:], codepoints[2:], strict=False)}
        return sha256(folded.encode("utf-8")).digest(), np.array(sorted(grams), dtype=np.uint64)

    def near_duplicate(left, right):
        left_id, a = signature(left)
        right_id, b = signature(right)
        if left_id == right_id:
            return True
        if len(a) > len(b):
            a, b = b, a
        if not len(a) or len(a) < 0.85 * len(b):
            return False
        shared = np.intersect1d(a, b, assume_unique=True).size
        return shared >= 0.85 * (len(a) + len(b) - shared)

    return near_duplicate


def replay_topical(spool, selection, embedder):
    import numpy as np

    options = selection.limits["topical"]
    batch_size = options["batch_size"]
    for source in selection.groups:
        tiers = [tier for tier in ("long", "medium") if selection.deficit(source, tier)]
        if not tiers:
            continue
        pairs = sorted(pair for kind, pair in selection.pairs if kind == source)
        groups = topical_pool(spool, source, pairs, options["pool_per_source"])
        stats = selection.topical[source]
        stats["pool"] = sum(map(len, groups.values()))
        stats["pool_reached_cap"] = stats["pool"] == options["pool_per_source"]
        near_duplicate = duplicate_checker()
        vectors_by_pair = defaultdict(list)
        member_positions = defaultdict(list)
        for key, pool in sorted(groups.items()):
            if len(pool) < 2:
                continue
            lengths = sorted((row["length"]["count"] for row, _, _ in pool), reverse=True)
            max_length = sum(lengths[:options["max_members"]])
            if max_length < (500 if "medium" in tiers else 1000):
                continue
            parts = []
            for start in range(0, len(pool), batch_size):
                texts = [row["sides"][0]["text"] for row, _, _ in pool[start:start + batch_size]]
                vec = np.asarray(embedder.embed(texts), dtype=np.float32)
                if (vec.ndim != 2 or vec.shape[0] != len(texts) or not vec.shape[1]
                        or not np.allclose(np.linalg.norm(vec, axis=1), 1, rtol=1e-5, atol=1e-6)):
                    raise ValueError("topical embedder must return one finite L2-normalized vector per input")
                if parts and parts[0].shape[1] != vec.shape[1]:
                    raise ValueError("topical embedder returned inconsistent dimensions across batches")
                parts.append(vec)
            keys = [member_keys(row, identity, raw) for row, identity, raw in pool]
            active = np.ones(len(pool), dtype=bool)
            for idx, candidate_keys in enumerate(keys):
                for member_key in candidate_keys:
                    member_positions[member_key].append((active, idx))
            vectors_by_pair[key[0]].append((pool, np.concatenate(parts), keys, active, max_length))
            stats["embedded"] += len(pool)
        for tier in tiers:
            with ExitStack() as stack:
                # Keep round-robin over language pairs even if one pair has more than one compatible corpus/role lane.
                pair_streams = []
                for lanes in vectors_by_pair.values():
                    streams = [
                        stack.enter_context(closing(topical_lane(pool, vectors, keys, active, tier, options, stats, near_duplicate)))
                        for pool, vectors, keys, active, max_length in lanes if max_length >= (1000 if tier == "long" else 500)
                    ]

                    def selected(streams=streams, member_positions=member_positions):
                        for row, selected_keys in round_robin(streams):
                            selection.observe(row)
                            if selection.select(row, None):
                                for selected_key in selected_keys:
                                    for active, idx in member_positions.pop(selected_key, ()):
                                        active[idx] = False
                                yield None

                    pair_streams.append(stack.enter_context(closing(selected())))
                for _ in round_robin(pair_streams):
                    if not selection.deficit(source, tier):
                        break
            if selection.deficit(source, tier) and not stats["truncated_seeds"][tier]:
                selection.exhausted[source].add(tier)


def write_pairs(ordered, inputs, root, limits, row_part, spool_part, embedder):
    with row_part.open("xb") as dest, closing(sqlite3.connect(spool_part)) as spool:
        # The spool is disposable, keyed by pair/tier lanes, and contains only the bounded sample.
        spool.execute("PRAGMA journal_mode=OFF")
        spool.execute("""CREATE TABLE candidates (
            merged INTEGER, source TEXT, tier TEXT, pair TEXT, position INTEGER, payload TEXT,
            PRIMARY KEY (merged, source, tier, pair, position)
        ) WITHOUT ROWID""")
        if embedder is not None:
            spool.execute("""CREATE INDEX topical_positions ON candidates (source, pair, position)
                             WHERE merged=0 AND tier!='long'""")
        selection = Selection(ordered, limits, dest)
        with closing(source_candidates(ordered, inputs, root, limits)) as candidates:
            for position, (row, identity) in enumerate(candidates):
                selection.observe(row)
                spool.execute("INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)", (
                    row["merged"], row["source"], row["tier"], row["pair"], position, encode((row, identity)),
                ))
        replay_lanes(spool, selection)
        if embedder is not None:
            replay_topical(spool, selection, embedder)
        dest.flush()
        os.fsync(dest.fileno())
        return selection.report(), dest.tell(), selection.sha.hexdigest()


def publish_rows(row_part, rows_path, digest):
    try:
        os.link(row_part, rows_path)
    except FileExistsError:
        if rows_path.is_symlink() or not rows_path.is_file():
            raise ValueError("existing digest-addressed pairwise rows are not a regular file") from None
        with rows_path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("existing digest-addressed pairwise rows failed integrity verification") from None


def sync_directory(path):
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def assemble(files, root, limits, excluded, *, model_dir=None, embedder=None):
    ordered = sorted(files, key=lambda f: (f.kind, f.repo, f.revision, f.path))
    inputs = []
    for file in ordered:
        path = file.local(root)
        state, digest = verify(file, path)
        if state != "verified":
            raise ValueError(f"clean_merge requires verified local bytes ({state}): {file.repo}/{file.path}")
        inputs.append(file.metadata() | {
            "sha256": digest, "status": state, "assembly_status": "holdout" if excluded_file(file) else "sampled",
        })
    if "topical" in limits:
        if embedder is None:
            configured = limits["topical"].get("model_dir")
            directory = model_dir or (Path(configured) if configured else root / TOPICAL_MODEL_DIR)
            embedder = MiniLM(directory)
    elif model_dir is not None or embedder is not None:
        raise ValueError("a topical model requires clean_merge.topical settings (use an empty object for defaults)")

    output = root / "clean_merge"
    output.mkdir(parents=True, exist_ok=True)
    manifest_name = "manifest.json"
    tag = uuid4().hex
    row_part = output / f".pairs.{tag}.part"
    spool_part = output / f".candidates.{tag}.sqlite"
    manifest_part = output / f".{manifest_name}.{tag}.part"
    try:
        sources, byte_size, digest = write_pairs(ordered, inputs, root, limits, row_part, spool_part, embedder)
        rows_name = f"pairs-{digest}.jsonl"
        manifest = {
            "schema_version": 1, "stage": "clean_merge", "release_status": "internal_only_not_cleared_for_release",
            "limits": limits, "length_policy": LENGTH_POLICY, "source_limitations": LIMITATIONS,
            "selection_policy": "Global native first, then same-row contiguous merges into source/tier shortfalls. "
                                "Each source/tier uses deterministic language-pair round-robin with backfill and "
                                "stable file/sample order within each pair. Long is selected before medium and "
                                "short within each pass; pairs are reporting strata, not caps. "
                                "Deduplicate selected normalized bitext and repeated known input units per source/pair. "
                                "Candidate counts are before dedup; known works are not summed across pairs or tiers. "
                                "Counts describe bounded samples, not full corpora or independently reviewed alignments.",
            "excluded": excluded, "inputs": inputs, "sources": sources,
            "output": {"file": rows_name, "bytes": byte_size, "sha256": digest,
                       "rows": sum(source["selected_total"] for source in sources.values())},
        }
        if embedder is not None:
            manifest["schema_version"] = 2
            manifest["selection_policy"] += (
                " After both passes, fill only medium and long deficits with topical bundles of independently paired "
                "native units from the same corpus/revision, train split and ordered language/role sides. Every neighbor "
                "meets the seed-side cosine floor; fixed ordering on anonymous segments does not establish direction. "
                "Known works are distinct within a bundle. No reuse of a raw unit across bundles within a source. "
                "Topical scores are not evidence of bilingual adequacy, original order or document coherence."
            )
            manifest["topical"] = {
                "model": embedder.metadata,
                "pool_policy": "Round-robin across pairs from all eligible bounded native candidates under 1000 count "
                               "units, even when not selected standalone; first eligible row per upstream row and pair. "
                               "Counts exclude oversized text values. Long is attempted before medium; no short bundles.",
                "max_chars_per_member_side": TOPICAL_MAX_SIDE_CHARS,
                "duplicate_policy": "Case-insensitive exact side match or >=0.85 alphanumeric trigram Jaccard on either "
                                    "side (first and last 256 alphanumerics for long sides); compare within bundle.",
                "search_policy": "At most max_neighbors_per_seed active neighbors above the cosine floor per seed, "
                                 "ordered by decreasing cosine with stable sample-order ties. Report truncated "
                                 "seeds and omitted neighbors separately from exhausted pool shortfalls.",
                "length_policy": "Sum member lengths; boundary markers do not count. Member spans are half-open "
                                 "Unicode character offsets on each rendered side, in identical member order.",
            }
        with manifest_part.open("x", encoding="utf-8", newline="\n") as dest:
            json.dump(manifest, dest, ensure_ascii=False, indent=2, sort_keys=True)
            dest.write("\n")
            dest.flush()
            os.fsync(dest.fileno())
        publish_rows(row_part, output / rows_name, digest)
        sync_directory(output)
        manifest_part.replace(output / manifest_name)
        sync_directory(output)
    except sqlite3.Error as exc:
        raise ValueError(f"clean_merge candidate spool failed: {exc}") from exc
    finally:
        row_part.unlink(missing_ok=True)
        spool_part.unlink(missing_ok=True)
        manifest_part.unlink(missing_ok=True)
    return output / manifest_name
