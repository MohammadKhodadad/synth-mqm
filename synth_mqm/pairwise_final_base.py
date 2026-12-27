"""Repeatable streaming views of the pinned Base for the full local pool."""

import json
import sqlite3
from contextlib import closing, contextmanager
from uuid import uuid4

from .pairwise_mqm_cohort import _verified_rows
from .pairwise_negatives import StageError, _private_open, encode, fingerprint

DIRECTED = {"global_voices": ("source_publication", "human_translation"),
            "par3": ("original_source", "human_english_alternative"),
            "wikimedia_cx": ("original_source", "published_target")}


def normalize(row):
    sides = row["sides"]
    if len(sides) != 2:
        raise StageError("approved Base row does not describe one bilingual pair")
    a, b = (side["language"] for side in sides)
    if a == b or row["pair"] not in {f"{a}-{b}", f"{b}-{a}"}:
        raise StageError("approved Base row does not describe one bilingual pair")
    expected = DIRECTED.get(row["source"])
    if expected:
        roles = {side.get("role"): side for side in sides}
        if roles.keys() != set(expected):
            raise StageError("directed source row has malformed or mixed bilingual roles")
        source, target = (roles[role] for role in expected)
        if row["source"] == "wikimedia_cx" and row["pair"] != f"{source['language']}-{target['language']}":
            raise StageError("Wikimedia CX lane disagrees with verified publication direction")
        if row["source"] == "par3" and (target["language"] != "en" or source["language"] == "en"):
            raise StageError("Par3 must pair an original non-English source with a human English alternative")
        orientation = "released_translation_direction" if row["source"] == "par3" else "verified_publication_direction"
    else:
        source, target = sorted(sides, key=lambda side: (side["language"] != "en", side["language"]))
        orientation = "english_first" if source["language"] == "en" else "language_code_order"
    return {
        "pair_id": row["id"], "pair": row["pair"], "tier": row["tier"], "split": row["split"],
        "origin": row["origin"], "source_kind": row["source"], "merged": row["merged"],
        "comparison_orientation": orientation,
        "work_fingerprint": row["provenance"].get("work_fingerprint"),
        "source_side": source, "positive_side": target, "provenance": row["provenance"],
        "alignment_evidence": row["alignment_evidence"], "length": row["length"],
    }


class PoolPairs:
    """Keep only the legal MQM cohort in memory; the rest streams from pinned disk."""

    def __init__(self, path, pins, selected):
        self.path, self.pins, self.selected = path, pins, selected
        self.judge_ids = {pair["pair_id"] for pair in selected}

    def __len__(self):
        return self.pins["rows"]

    def __iter__(self):
        # Prioritize legal groups for RTT in case the cumulative budget expires early.
        for pair in self.selected:
            yield pair | {"merged": False, "comparison_orientation": "english_first"}
        for row in _verified_rows(self.path, self.pins):
            if row["id"] not in self.judge_ids:
                yield normalize(row)


class _RttOrder:
    def __init__(self, db):
        self.db = db

    def __iter__(self):
        for (payload,) in self.db.execute(
            "SELECT ranked.payload FROM schedule JOIN ranked ON ranked.rowid=schedule.idx ORDER BY ordinal"
        ):
            yield json.loads(payload)


@contextmanager
def rtt_order(pairs, seed, out):
    """Interleave sources, then their lanes, without retaining their texts in memory."""
    path = out / f".rtt-order-{uuid4().hex}.sqlite"
    try:
        _private_open(path).close()
        with closing(sqlite3.connect(path)) as db:
            db.executescript(
                "PRAGMA temp_store=MEMORY; PRAGMA cache_size=-8192; PRAGMA journal_mode=OFF;"
                "CREATE TABLE ranked (source TEXT, lane TEXT, priority INTEGER, row_key TEXT, payload TEXT)"
            )
            db.executemany("INSERT INTO ranked VALUES (?, ?, ?, ?, ?)", (
                (fingerprint([seed, row["source_kind"]]), fingerprint([seed, row["pair"]]),
                 row["pair_id"] in pairs.judge_ids, fingerprint([seed, row["pair_id"]]), encode(row))
                for row in pairs
            ))
            db.executescript("""
                CREATE TABLE schedule AS
                    WITH lanes AS (
                        SELECT source, lane, row_key, rowid AS idx,
                               ROW_NUMBER() OVER (PARTITION BY source,lane ORDER BY priority DESC,row_key) AS lane_turn
                        FROM ranked
                    ), sources AS (
                        SELECT source, idx,
                               ROW_NUMBER() OVER (PARTITION BY source ORDER BY lane_turn,lane,row_key) AS source_turn
                        FROM lanes
                    )
                    SELECT ROW_NUMBER() OVER (ORDER BY source_turn,source) AS ordinal,idx FROM sources;
                CREATE UNIQUE INDEX schedule_order ON schedule(ordinal);
            """)
            yield _RttOrder(db)
    finally:
        path.unlink(missing_ok=True)
