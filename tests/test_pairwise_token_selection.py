import sqlite3
from collections import Counter
from types import SimpleNamespace

import pytest

from synth_mqm import pairwise_token_base as base
from synth_mqm.pairwise_final_leakage import _Graph
from synth_mqm.pairwise_negatives import encode
from synth_mqm.pairwise_token_selection import select_v2


def _count(text):
    return len(text.split()) + 2


@pytest.fixture
def pool():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE fitting(obs TEXT PRIMARY KEY, source TEXT, pair TEXT, tier TEXT, rank INTEGER,
                             merged INTEGER, id TEXT, payload TEXT) WITHOUT ROWID;
        CREATE INDEX fitting_rank ON fitting(source,tier,pair,rank,merged,id,obs);
        CREATE TABLE reachable_nodes(node TEXT PRIMARY KEY);
        CREATE TABLE edges(a TEXT,b TEXT,PRIMARY KEY(a,b));
    """)

    def add(key, n, *, language="fr", book=None, paragraph=0, held=False):
        source = "par3" if book else "scielo"
        sides = [{"language": lang, "role": role, "text": " ".join([f"{key}-{lang}"] * n)}
                 for lang, role in ((language, "original_source"), ("en", "human_english_alternative"))]
        provenance = {"source_detail": {"book": book, "paragraph_id": paragraph}, "work_fingerprint": book}
        row = base._record(source, sides, "excerpt", "fixture", provenance, False, (n + 2, n + 2))
        db.execute("INSERT INTO fitting VALUES (?,?,?,?,?,?,?,?)",
                   (key, source, row["pair"], row["tier"], -n - 2, 0, row["id"], encode(row)))
        if held:
            db.execute("INSERT INTO reachable_nodes VALUES (?)", (key,))
        return row["id"]

    receipts = {source: Counter() for source in base.SOURCES}
    lanes = base._ordered_pair_counts([], SimpleNamespace(lane_files=[]))

    def select(short, medium, long=0, surplus=100, cap=20, counter=_count, floor=None):
        selection = {
            "targets": {"short": short, "medium": medium, "long": long},
            "max_bundles_per_source": {"medium": cap, "long": cap},
            "surplus_shorts_per_source": surplus,
            "packing_targets": {"medium": [768, 1536], "long": [2560, 3584, 5120, 7168]},
        }
        if floor is not None:
            selection["min_long_bundles_per_source"] = floor
        return select_v2(_Graph(db), counter, selection, receipts, lanes)

    yield SimpleNamespace(db=db, add=add, select=select, receipts=receipts, lanes=lanes)
    db.close()


def test_balanced_native_and_packed_lanes_exclude_holdouts_and_shorter_surplus(pool):
    pool.add("held", 510, held=True)
    for lang in ("de", "fr"):
        for i in range(8):
            pool.add(f"{lang}{i}", 505 - i - (lang == "fr") * 50, language=lang)
    selected, bundles = pool.select(2, 5, surplus=8, cap=2)
    assert [node for node, _ in selected] == ["de0", "fr0"]
    assert [row["pair"] for _, row in bundles] == ["de-en", "fr-en"]
    assert [row["length"]["count"] for _, row in bundles] == [1009, 1812]
    assert pool.receipts["scielo"]["holdout_short"] == 1
    assert pool.receipts["scielo"]["surplus_not_pooled_short"] == 6
    assert pool.lanes["scielo"]["fr-en"]["short"]["available_genuine"] == 8
    assert pool.db.in_transaction
    pool.db.rollback()
    assert pool.db.execute("SELECT count(*) FROM fitting").fetchone() == (0,)


def test_prefers_same_book_skips_overlaps_and_links_all_members(pool):
    pool.add("native", 800, book="A")
    pool.add("overlap", 510, book="A")
    for book in ("A", "B"):
        for i in (1, 2):
            pool.add(f"{book}{i}", 400 - i, book=book, paragraph=i)
    selected, bundles = pool.select(0, 3)
    assert [node for node, _ in selected] == ["native"]
    assert pool.receipts["par3"]["duplicate_or_overlapping_short"] == 1
    assert len(bundles) == 2
    seen = set()
    for node, row in bundles:
        base._validate_row(row, _count, seen)
        assert row["origin"] == base.BUNDLE
        works = {member["provenance"]["work_fingerprint"] for member in row["provenance"]["members"]}
        book, = works
        linked = {alias for alias, in pool.db.execute("SELECT b FROM edges WHERE a=?", (node,))}
        assert {book + "1", book + "2"} <= linked
    assert len(seen) == 4


def test_cross_work_fallback_uses_leftovers_once_and_exactly_recounts_short_tail(pool):
    for i in range(8):
        pool.add(f"item{i}", 440 if i < 6 else 300, book=f"book{i}")
    selected, bundles = pool.select(0, 3, long=3)
    assert not selected
    assert [(row["tier"], row["length"]["count"]) for _, row in bundles] == [("long", 2642), ("medium", 602)]
    seen = set()
    for _, row in bundles:
        base._validate_row(row, _count, seen)
    assert len(seen) == 8


def test_long_cycle_and_nonadditive_token_counts(pool):
    def joined_count(text):
        return _count(text) - text.count(base.SEPARATOR)

    # Six standalone passages predict 2564 tokens, but joined they only have 2559.
    for i in range(46):
        pool.add(f"item{i}", 427)
    _, bundles = pool.select(0, 0, long=4, counter=joined_count)
    assert [row["length"]["count"] for _, row in bundles] == [2985, 3837, 5541, 7245]
    seen = set()
    for _, row in bundles:
        base._validate_row(row, joined_count, seen)
    assert len(seen) == 46


@pytest.mark.parametrize(("target", "floor", "surplus", "expected"), [
    (1, 2, 14, ["medium", "long", "long"]),
    (2, 2, 14, ["long", "medium", "long"]),
    (2, 2, 8, ["long", "medium"]),
    (3, 1, 18, ["long", "long", "medium"]),
])
def test_long_bundle_floor_uses_only_leftovers_without_reducing_ordinary_yield(pool, target, floor, surplus, expected):
    pool.add("native", 2600)
    for i in range(20):
        pool.add(f"short{i}", 500)
    selected, bundles = pool.select(1, 1, long=target, surplus=surplus, floor=floor)
    assert len(selected) == 2 and selected[0][0] == "native"
    assert [row["tier"] for _, row in bundles] == expected
    seen = set()
    for _, row in bundles:
        base._validate_row(row, _count, seen)
    assert seen.isdisjoint(row["id"] for _, row in selected)
