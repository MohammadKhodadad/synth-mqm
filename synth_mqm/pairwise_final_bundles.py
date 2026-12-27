"""Deterministic long bundles of independent training bitext pairs."""

import json
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from random import Random
from uuid import uuid4

from .pairwise_assemble import CJK, LENGTH_POLICY, count_units, counting_side
from .pairwise_final_base import normalize
from .pairwise_negatives import StageError, _check_edits, _private_open, encode, fingerprint

ORIGIN = "independent_short_bundle"
MARKER = "[PAIRWISE_LONG_BUNDLE_BOUNDARY]"
SEPARATOR = f"\n\n{MARKER}\n\n"
SHORT_MIN, SHORT_MAX = LENGTH_POLICY["thresholds"]["short"]
LONG_MIN = LENGTH_POLICY["thresholds"]["long"][0]
MAX_PER_SOURCE = 2000
BUNDLE_POLICY = {
    "version": "independent-short-bundles-v1",
    "min_long_units": LONG_MIN,
    "separator": SEPARATOR,
}


def long_bundle_policy(settings):
    if (not isinstance(settings, dict) or settings.keys() != {"max_per_source"}
            or type(settings["max_per_source"]) is not int or not 0 <= settings["max_per_source"] <= MAX_PER_SOURCE):
        raise StageError(f"pipeline.long_bundle_policy requires only integer max_per_source in 0..{MAX_PER_SOURCE}")
    return BUNDLE_POLICY | settings


def _length(sides, source):
    langs = [side["language"] for side in sides]
    index, unit = counting_side(langs)
    # Match Global Voices' existing script-tagged CJK measurement.
    if source == "global_voices" and all(lang.split("-", 1)[0] in CJK for lang in langs):
        index, unit = langs.index(min(langs)), "cjk_units"
    return {"side": langs[index], "unit": unit, "count": count_units(sides[index]["text"], unit)}


def _bundle(members):
    first = members[0]
    chunks = [[], []]
    ends = [0, 0]
    entries = []
    for member in members:
        spans = []
        for i, side in enumerate(member["sides"]):
            if ends[i]:
                chunks[i].append(SEPARATOR)
                ends[i] += len(SEPARATOR)
            text = side["text"]
            spans.append([ends[i], ends[i] + len(text)])
            chunks[i].append(text)
            ends[i] += len(text)
        entries.append({k: member[k] for k in ("id", "pair", "origin", "merged", "alignment_evidence", "length",
                                              "provenance", "input_sides")} | {"output_char_spans": spans})
    sides = [{k: side[k] for k in ("language", "role")} | {"text": "".join(text)}
             for side, text in zip(first["sides"], chunks, strict=True)]
    return {
        "id": fingerprint([BUNDLE_POLICY["version"], [member["id"] for member in members]]),
        "source": first["source"], "pair": first["pair"], "split": first["split"],
        "tier": "long", "origin": ORIGIN, "merged": False,
        "alignment_evidence": "exact_bilingual_member_boundaries_only",
        "sides": sides,
        "length": first["length"] | {"count": sum(member["length"]["count"] for member in members)},
        "provenance": {"work_fingerprint": None, "members": entries, "separator": SEPARATOR},
    }


class _ShortPairs:
    def __init__(self, db, max_per_source):
        self.db = db
        self.max_per_source = max_per_source

    def add(self, row):
        if (not self.max_per_source or row["split"] != "train" or row["tier"] != "short"
                or row["origin"] in {"topical_bundle", ORIGIN}):
            return
        directed = normalize(row)
        sides = [directed["source_side"], directed["positive_side"]]
        if any(not side["text"].strip() or MARKER in side["text"] for side in sides):
            return
        length = _length(sides, row["source"])
        if length != row["length"] or not SHORT_MIN <= length["count"] <= SHORT_MAX:
            return  # Preserve the approved row, but do not promote it as a verified short member.
        key = encode([row["pair"], row["split"], [(side["language"], side["role"]) for side in sides]])
        input_sides = [{k: v for k, v in side.items() if k != "text"} for side in row["sides"]]
        self.db.execute("INSERT INTO candidates VALUES (?, ?, ?, ?)",
                        (row["source"], key, row["id"], encode(row | {"sides": sides, "input_sides": input_sides})))

    def bundles(self):
        counts = Counter()
        lanes = self.db.execute("SELECT DISTINCT source, lane FROM candidates ORDER BY source, lane")
        for source, lane in lanes:
            if counts[source] >= self.max_per_source:
                continue
            rows = self.db.execute("SELECT payload FROM candidates WHERE source=? AND lane=? ORDER BY id", (source, lane))
            members, units = [], 0
            for (payload,) in rows:
                member = json.loads(payload)
                members.append(member)
                units += member["length"]["count"]
                if units >= LONG_MIN:
                    yield _bundle(members)
                    members, units = [], 0
                    counts[source] += 1
                    if counts[source] == self.max_per_source:
                        break


@contextmanager
def short_pairs(directory, max_per_source):
    """Keep eligible member texts on private disk, in a stable order independent of import order."""
    path = directory / f".long-bundles-{uuid4().hex}.sqlite"
    try:
        _private_open(path).close()
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                PRAGMA journal_mode=OFF;
                PRAGMA temp_store=MEMORY;
                PRAGMA cache_size=-8192;
                CREATE TABLE candidates(source TEXT,lane TEXT,id TEXT,payload TEXT,
                                        PRIMARY KEY(source,lane,id)) WITHOUT ROWID;
            """)
            yield _ShortPairs(db, max_per_source)
    finally:
        path.unlink(missing_ok=True)


def render_in_member(pair, seed, render):
    base = pair["positive_side"]["text"]
    if pair.get("origin") != ORIGIN:
        return render(base)
    members = pair["provenance"]["members"]
    member = Random(seed).choice(members)
    start, end = member["output_char_spans"][1]
    result = render(base[start:end])
    if result["status"] != "generated":
        return result
    if not result["text"].strip() or MARKER in result["text"]:
        return {"status": "no_candidate", "reason": "bundle_member_boundary_not_preserved"}
    edits = [edit | {"start": start + edit["start"], "end": start + edit["end"]} for edit in result["edits"]]
    shifted = result | {"text": base[:start] + result["text"] + base[end:], "edits": edits,
                        "bundle_member_id": member["id"]}
    if "rule_evidence" in result:
        evidence = result["rule_evidence"]
        shifted["rule_evidence"] = evidence | {"span_start": start + evidence["span_start"],
                                               "span_end": start + evidence["span_end"]}
    check_bundle_edit(pair, shifted)
    return shifted


def check_bundle_edit(pair, result):
    if pair.get("origin") != ORIGIN:
        return
    base = pair["positive_side"]["text"]
    _check_edits(base, result)
    members = pair["provenance"]["members"]
    member = next((m for m in members if m["id"] == result.get("bundle_member_id")), None)
    if member is None:
        raise StageError("bundle negative has no eligible member identity")
    start, end = member["output_char_spans"][1]
    if any(not start <= e["start"] <= e["end"] <= end for e in result["edits"]):
        raise StageError("bundle negative edits cross a member boundary")
    shifted_end = end + len(result["text"]) - len(base)
    text = result["text"][start:shifted_end]
    if not text.strip() or MARKER in text:
        raise StageError("bundle negative does not preserve matched passage boundaries")
    if (evidence := result.get("rule_evidence")) is not None:
        a, b = evidence["span_start"], evidence["span_end"]
        if not start <= a <= b <= shifted_end or result["text"][a:b] != evidence["span_text"]:
            raise StageError("bundle rule evidence does not match its shifted evaluation span")
