"""Deterministic, lane-balanced selection from the offline Base v2 fitting table."""

from collections import Counter, deque
from itertools import groupby, islice
from operator import itemgetter

from .pairwise_adapters import SEGMENT_SOURCES
from .pairwise_negatives import encode, fingerprint
from .pairwise_token_lengths import bundle_passages, marker_free_bundle, pack_stream


def _round_robin(streams):
    active = deque(map(iter, streams))
    while active:
        stream = active.popleft()
        item = next(stream, None)
        if item is not None:
            active.append(stream)
            yield item


def _reserve(db, directed, spans):
    if db.execute("SELECT 1 FROM reserved WHERE digest=?", (directed,)).fetchone():
        return False
    intervals = [(encode(anchor), start, end) for anchor, (start, end) in spans]
    # Reserved spans are disjoint. Only the last interval starting before end can overlap.
    for anchor, start, end in intervals:
        previous = db.execute(
            "SELECT stop FROM occupied WHERE anchor=? AND start<? ORDER BY start DESC LIMIT 1",
            (anchor, end),
        ).fetchone()
        if previous and previous[0] > start:
            return False
    db.execute("INSERT INTO reserved VALUES (?)", (directed,))
    for interval in intervals:
        db.execute("INSERT INTO occupied VALUES (?,?,?)", interval)
    return True


def _eligible(db, source, name, bucket, lanes, load, directed, spans):
    def available(pair):
        query = """SELECT obs FROM fitting LEFT JOIN reachable_nodes ON node=obs
                   WHERE source=? AND tier=? AND pair=? AND node IS NULL ORDER BY rank,merged,id,obs"""
        for node, in db.execute(query, (source, name, pair)):
            row = load(node)
            bucket[f"surplus_not_pooled_{name}"] -= 1
            if _reserve(db, fingerprint(directed(row["sides"])), spans(row)):
                yield node, row
            else:
                bucket[f"duplicate_or_overlapping_{name}"] += 1

    query = """SELECT pair,count(*),count(node) FROM fitting LEFT JOIN reachable_nodes ON node=obs
               WHERE source=? AND tier=? GROUP BY pair ORDER BY pair"""
    streams = []
    for pair, total, held in db.execute(query, (source, name)):
        bucket[f"holdout_{name}"] += held
        bucket[f"surplus_not_pooled_{name}"] += total - held
        lanes[pair][name]["available_genuine"] += total - held
        if total > held:
            streams.append(available(pair))
    return _round_robin(streams)


def _pack(db, pair, name, counter, *, target, separator, load, texts_of, on_overflow):
    # Each pass reads immutable surplus metadata. Accepted ids live in a separate table.
    for work, predicate, order in (("work", "AND work IS NOT NULL", "work,"), ("NULL", "", "")):
        query = f"""SELECT layout,{work} AS grouping,obs,a,b FROM surplus
                    WHERE pair=? {predicate} AND NOT EXISTS (SELECT 1 FROM spent WHERE spent.obs=surplus.obs)
                    ORDER BY layout,{order}size DESC,obs"""
        for _, group in groupby(db.execute(query, (pair,)), itemgetter(0, 1)):
            entries = ((node, a, b) for _, _, node, a, b in group)
            yield from pack_stream(entries, name, counter, target=target, separator=separator,
                                   load=load, texts_of=texts_of, on_overflow=on_overflow)


def _bundles(db, pairs, counter, selection, limits, bucket, load):
    from .pairwise_token_base import SEPARATOR, _directed, _make_bundle, _texts

    floor = selection.get("min_long_bundles_per_source", 0)
    long_packed = 0

    # Use leftover passages only after the ordinary long and medium packing passes.
    def passes():
        yield from limits.items()
        if limits["long"] < floor:
            yield "long", floor - long_packed

    for name, limit in passes():
        if not limit:
            continue
        targets = deque(selection["packing_targets"][name])

        def target(targets=targets):
            return targets[0]

        def overflow(name=name):
            bucket[f"bundle_{name}_trial_over_limit"] += 1

        streams = [_pack(db, pair, name, counter, target=target, separator=SEPARATOR,
                         load=load, texts_of=_texts, on_overflow=overflow) for pair in sorted(pairs)]
        for members, texts, measured in _round_robin(streams):
            bundle = _make_bundle(members, texts, measured)
            if not _reserve(db, fingerprint(_directed(bundle["sides"])), ()):
                bucket[f"duplicate_bundle_{name}"] += 1
                continue
            for node, _ in members:
                db.execute("INSERT INTO spent VALUES (?)", (node,))
            targets.rotate(-1)
            if name == "long":
                long_packed += 1
            yield members, bundle
            limit -= 1
            if not limit:
                break


def select_v2(graph, counter, selection, receipt, pair_counts):
    from .pairwise_token_base import (
        SEPARATOR,
        SOURCES,
        _content,
        _directed,
        _spans,
        cx,
    )

    db = graph.db
    db.execute("CREATE TEMP TABLE reserved(digest TEXT PRIMARY KEY) WITHOUT ROWID")
    db.execute("CREATE TEMP TABLE occupied(anchor TEXT,start INTEGER,stop INTEGER,PRIMARY KEY(anchor,start)) WITHOUT ROWID")
    db.execute("""CREATE TEMP TABLE surplus(pair TEXT,layout TEXT,work TEXT,size INTEGER,obs TEXT,
                  a INTEGER,b INTEGER)""")
    db.execute("CREATE INDEX temp.surplus_work ON surplus(pair,layout,work,size DESC,obs) WHERE work IS NOT NULL")
    db.execute("CREATE INDEX temp.surplus_lane ON surplus(pair,layout,size DESC,obs)")
    db.execute("CREATE TEMP TABLE spent(obs TEXT PRIMARY KEY) WITHOUT ROWID")

    def load(node):
        payload, = db.execute("SELECT payload FROM fitting WHERE obs=?", (node,)).fetchone()
        return cx._load(payload)

    selected, bundles = [], []
    kept = {source: Counter() for source in SOURCES}
    surplus = {}
    for name in ("long", "medium", "short"):
        for source in SOURCES:
            stream = _eligible(db, source, name, receipt[source], pair_counts[source], load, _directed, _spans)
            for item in islice(stream, selection["targets"][name]):
                selected.append(item)
                kept[source][name] += 1
            if name == "short":
                surplus[source] = stream

    # Reserve all genuine rows across all sources before spending any shorts on bundles.
    for source, stream in surplus.items():
        limits = {name: min(selection["targets"][name] - kept[source][name], selection["max_bundles_per_source"][name])
                  for name in ("long", "medium")}
        if not any(limits.values()) and not selection.get("min_long_bundles_per_source", 0):
            stream.close()
            continue
        pairs = set()
        for node, row in islice(stream, selection["surplus_shorts_per_source"]):
            layout = encode(([(side["language"], side["role"]) for side in row["sides"]], row["split"]))
            pairs.add(row["pair"])
            # Segment work ids identify raw rows, not a shared document.
            work = None if source in SEGMENT_SOURCES else row["provenance"]["work_fingerprint"]
            db.execute("INSERT INTO surplus VALUES (?,?,?,?,?,?,?)",
                       (row["pair"], layout, work, row["length"]["count"], node, *row["length"]["sides"]))
        stream.close()
        for members, bundle in _bundles(db, pairs, counter, selection, limits, receipt[source], load):
            sides = bundle["sides"]
            node = fingerprint(("bundle-observation", bundle["id"]))
            passages = bundle_passages(sides, bundle["provenance"]["members"], SEPARATOR)
            graph._link(node, _content(sides) | _content(marker_free_bundle(sides, passages))
                        | {native_node for native_node, _ in members})
            pair_counts[source][bundle["pair"]][bundle["tier"]]["eligible_bundled"] += 1
            bundles.append((node, bundle))
        receipt[source]["unused_pooled_short"], = db.execute(
            "SELECT (SELECT count(*) FROM surplus) - (SELECT count(*) FROM spent)"
        ).fetchone()
        db.execute("DELETE FROM surplus")
        db.execute("DELETE FROM spent")
    for table in ("spent", "surplus", "occupied", "reserved"):
        db.execute(f"DROP TABLE temp.{table}")
    return selected, bundles
