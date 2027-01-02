"""Build or independently replay-verify an offline seven-source token Base."""

import argparse
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from uuid import uuid4

from . import pairwise_wikimedia as cx
from .pairwise_adapters import excluded_file, pairs_for
from .pairwise_final_cleaning import CLEANING_VERSION, _assess
from .pairwise_final_leakage import LEAKAGE_POLICY, _content, leakage_graph, work_aliases
from .pairwise_final_pipeline import pinned_json
from .pairwise_negatives import StageError, _private_open, _sync_directory, encode, fingerprint
from .pairwise_token_base_inputs import (
    CX_ALIGNMENT,
    CX_ROLES,
    SOURCES,
    config_settings,
    original_inputs,
    original_rows,
    pinned_holdouts,
    raw_holdouts,
    tokenizer_input,
    wikipedia_inputs,
    wikipedia_sections,
)
from .pairwise_token_lengths import BOUNDS, bundle_passages, counts, marker_free_bundle, pack_surplus, tier

CONTRACT = "seven-source-token-base-v1"
ROWS = "token-base-rows.jsonl"
MANIFEST = "token-base-manifest.json"
BUNDLE = "token_base_noncontiguous_bundle"
SEPARATOR = "\n\n"
LEGACY_SEPARATOR = "\n\n[PAIRWISE_TOKEN_BASE_BOUNDARY]\n\n"
LENGTH_UNIT = "xlmr_tokens_with_specials"
MAX_ROW = 16 << 20
IMPLEMENTATION = (
    "pairwise_token_base.py", "pairwise_token_base_inputs.py", "pairwise_token_lengths.py",
    "pairwise_adapters.py", "pairwise_pipeline.py", "pairwise_profile.py", "pairwise_wikimedia.py",
    "pairwise_final_leakage.py", "pairwise_final_cleaning.py", "pairwise_final_bundles.py",
    "pairwise_final_pipeline.py", "pairwise_negatives.py", "pairwise_assemble.py",
)


def _observation_aliases(sides, provenance, constituent_sides):
    aliases = work_aliases(provenance) | _content(sides)
    for member in constituent_sides:
        aliases.update(_content(member))
    return aliases


def _texts(row):
    return tuple(side["text"] for side in row["sides"])


def _identity(source, sides):
    return fingerprint((CONTRACT, source, _directed(sides)))


def _directed(sides):
    return [(side["language"], side["text"]) for side in sides]


def _length(measured):
    return {"unit": LENGTH_UNIT, "count": max(measured), "sides": list(measured)}


def _record(source, sides, origin, evidence, provenance, merged, measured):
    return {
        "base_contract": CONTRACT, "id": _identity(source, sides), "source": source,
        "pair": "-".join(side["language"] for side in sides), "sides": sides,
        "split": "train", "tier": tier(max(measured)), "length": _length(measured),
        "origin": origin, "alignment_evidence": evidence, "provenance": provenance, "merged": merged,
    }


def _is_cx_dump_section(row):
    prov = row["provenance"]
    detail = prov["source_detail"]
    section, = prov["constituents"]
    tid, sid = detail["translation_id"], section["key"]
    dump = cx.DumpPin(prov["revision"], prov["path"], detail["dump_size"], detail["dump_sha256"])
    return (
        row["origin"] == "segment" and row["merged"] is False
        and row["alignment_evidence"] == CX_ALIGNMENT
        and detail.keys() == {"translation_id", "dump_url", "dump_sha256", "dump_size", "inventory_sha256",
                              "target_editing_origin"}
        and section.keys() == {"key", "dump_record", "mt_engine", "mt_status"}
        and cx._SECTION.fullmatch(f"{tid}/{sid}") and detail["target_editing_origin"] == "unknown"
        and prov["repo"] == cx.DUMP_ROOT and detail["dump_url"] == dump.url
        and cx._sha(dump.sha256) and cx._sha(detail["inventory_sha256"]) and type(dump.size) is int and dump.size > 0
        and prov["work_fingerprint"] == fingerprint((cx.SOURCE, "cx_translation_id", tid))
        and type(section["dump_record"]) is int and section["dump_record"] > 0
        and prov["raw_location"] == [section["dump_record"]]
        and section["mt_status"] in {"recorded_mt_differs", "raw_mt_not_recorded"}
    )


def _make_bundle(members, texts, measured, *, separator=SEPARATOR):
    _, first = members[0]
    offsets = [0, 0]
    lineage = []
    for _, member in members:
        spans = []
        for i, text in enumerate(_texts(member)):
            end = offsets[i] + len(text)
            spans.append([offsets[i], end])
            offsets[i] = end + len(separator)
        lineage.append({key: member[key] for key in ("id", "origin", "merged", "provenance", "alignment_evidence")}
                       | {"output_char_spans": spans})
    sides = [side | {"text": text} for side, text in zip(first["sides"], texts, strict=True)]
    return _record(first["source"], sides, BUNDLE, "disjoint_eligible_short_pairs_with_explicit_boundaries",
                   {"separator": separator, "members": lineage}, True, measured)


def _validate_row(row, counter, member_ids):
    """Check final rows and reconstruct every bundle leaf independently."""
    try:
        if (row["base_contract"] != CONTRACT or row["source"] not in SOURCES or row["split"] != "train"
                or row.get("candidate_only") is not None or row.get("production_eligible") is not None):
            raise StageError("non-Base, candidate-only or holdout row in the token Base")
        sides = row["sides"]
        source = row["source"]
        layout = tuple((side["language"], side["role"]) for side in sides)
        _content(sides)
        if row["pair"] != "-".join(lang for lang, _ in layout) or row["id"] != _identity(source, sides):
            raise StageError("token Base row identity or direction differs")
        roles = tuple(role for _, role in layout)
        if ((source == cx.SOURCE and (roles != CX_ROLES
                                      or tuple(lang for lang, _ in layout) not in cx.LANES))
                or (source == "par3" and (roles != ("original_source", "human_english_alternative")
                                         or layout[0][0] == "en" or layout[1][0] != "en"))):
            raise StageError("directed token Base row disagrees with its released direction")
        measured = counts(_texts(row), counter)
        if row["tier"] is None or row["tier"] != tier(max(measured)) or row["length"] != _length(measured):
            raise StageError("token Base row does not fit its independently measured token tier")
        if row["origin"] != BUNDLE:
            if row["origin"] not in {"segment", "excerpt", "full_document"}:
                raise StageError("unsupported native token Base origin")
            if source == cx.SOURCE and not _is_cx_dump_section(row):
                raise StageError("invalid Wikimedia paired dump section in token Base")
            return
        provenance = row["provenance"]
        members = provenance["members"]
        separator = provenance["separator"]
        if (len(members) < 2 or separator not in (SEPARATOR, LEGACY_SEPARATOR) or row["tier"] == "short"
                or row["merged"] is not True
                or row["alignment_evidence"] != "disjoint_eligible_short_pairs_with_explicit_boundaries"):
            raise StageError("invalid token Base bundle lineage")
        for member, rendered in zip(members, bundle_passages(sides, members, separator), strict=True):
            key = member["id"]
            if key in member_ids or key == row["id"] or member["origin"] == BUNDLE:
                raise StageError("reused, self-referential or nested token Base bundle member")
            child = _record(source, rendered, member["origin"], member["alignment_evidence"], member["provenance"],
                            member["merged"], counts((side["text"] for side in rendered), counter))
            if child["id"] != key or child["tier"] != "short":
                raise StageError("token Base bundle member differs from a pinned short identity")
            _validate_row(child, counter, member_ids)
            member_ids.add(key)
    except StageError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise StageError("malformed token Base row or bundle lineage") from exc


def _spans(row):
    prov, source = row["provenance"], row["source"]
    detail = prov["source_detail"]
    langs = [side["language"] for side in row["sides"]]
    if source == cx.SOURCE:
        section, = prov["constituents"]
        yield (source, detail["translation_id"], section["key"]), (0, 1)
        return
    elif source == "multi_eurlex":
        anchors = [(source, lang, detail["celex_id"]) for lang in langs]
    elif source == "dochplt":
        anchors = [(source, lang, page) for lang, page in zip(langs, detail["page_ids"], strict=True)]
    elif source == "par3":
        yield (source, langs[0], detail["book"]), (detail["paragraph_id"], detail["paragraph_id"] + 1)
        return
    else:
        return
    for section in prov["constituents"]:
        yield from zip(anchors, section["spans"], strict=True)


def _select(graph, counter, selection, receipt, pair_counts):
    targets = selection["targets"]
    pools, positions = defaultdict(list), defaultdict(list)
    seen, selected, bundles, kept, pooled = set(), [], [], Counter(), Counter()
    for name in ("long", "medium", "short"):
        for source in SOURCES:
            bucket = receipt[source]
            query = """SELECT obs,pair,node IS NOT NULL FROM fitting LEFT JOIN reachable_nodes ON node=obs
                       WHERE source=? AND tier=? ORDER BY rank, merged, id, obs"""
            for node, pair, held in graph.db.execute(query, (source, name)):
                if held:
                    bucket[f"holdout_{name}"] += 1
                    continue
                pair_counts[source][pair][name]["available_genuine"] += 1
                reserve_full = kept[source, name] >= targets[name]
                if reserve_full and (name != "short" or pooled[source] >= selection["surplus_shorts_per_source"]):
                    bucket[f"surplus_not_pooled_{name}"] += 1
                    continue
                payload, = graph.db.execute("SELECT payload FROM fitting WHERE obs=?", (node,)).fetchone()
                row = cx._load(payload)
                directed = fingerprint(_directed(row["sides"]))
                spans = list(_spans(row))
                if directed in seen or any(prev_start < end and start < prev_end
                                           for anchor, (start, end) in spans for prev_start, prev_end in positions[anchor]):
                    bucket[f"duplicate_or_overlapping_{name}"] += 1
                    continue
                seen.add(directed)
                for anchor, extent in spans:
                    positions[anchor].append(extent)
                if reserve_full:
                    group = tuple((side["language"], side["role"]) for side in row["sides"]), row["split"]
                    pools[source, group].append((node, row))
                    pooled[source] += 1
                else:
                    selected.append((node, row))
                    kept[source, name] += 1
    for source in SOURCES:
        by_group = {group: items for (kind, group), items in pools.items() if kind == source}
        packed = pack_surplus(
            by_group, counter, {name: targets[name] - kept[source, name] for name in ("long", "medium")},
            selection["max_bundles_per_source"], separator=LEGACY_SEPARATOR, counts_of=lambda item: item[1]["length"]["sides"],
            texts_of=lambda item: _texts(item[1]), key_of=lambda item: item[1]["id"], rank=lambda item: item[1]["id"],
            on_overflow=lambda name, _, source=source: receipt[source].update([f"bundle_{name}_trial_over_limit"]),
        )
        for _, members, texts, measured in packed:
            bundle = _make_bundle(members, texts, measured, separator=LEGACY_SEPARATOR)
            node = fingerprint(("bundle-observation", bundle["id"]))
            sides = bundle["sides"]
            passages = bundle_passages(sides, bundle["provenance"]["members"], LEGACY_SEPARATOR)
            graph._link(node, _content(sides) | _content(marker_free_bundle(sides, passages))
                        | {native_node for native_node, _ in members})
            pair_counts[source][bundle["pair"]][bundle["tier"]]["eligible_bundled"] += 1
            bundles.append((node, bundle))
    return selected, bundles


def _ordered_pair_counts(files, inventory):
    def tiers():
        return {name: dict.fromkeys(("eligible_genuine", "eligible_bundled", "available_genuine",
                                    "retained_genuine", "retained_bundled"), 0) for name in BOUNDS}

    counts = {source: defaultdict(tiers) for source in SOURCES}
    for file in files:
        if not excluded_file(file):
            for left, right in pairs_for(file):
                if left != right:
                    counts[file.kind][f"{left}-{right}"]
    for lane in inventory.lane_files:
        counts[cx.SOURCE]["-".join(lane)]
    return counts


def _progress(stage, **fields):
    if os.name == "posix":
        import resource
        fields["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(encode({"stage": stage, "time": int(time.time()), **fields}), file=sys.stderr, flush=True)


def _implementation(v2):
    names = IMPLEMENTATION + (("pairwise_token_selection.py",) if v2 else ())
    return {name: sha256(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in names}


def _plan(config, config_sha, out, counter, tokenizer, *, checkpoint=None, resume=False, reselect=False):
    v2 = "packing_targets" in config["selection"]
    implementation = _implementation(v2)
    _progress("verify_inputs")
    wiki = wikipedia_inputs(config["wikimedia"])
    files, root, raw_pins = original_inputs(config["raw"])
    receipts = {source: Counter() for source in SOURCES}
    pair_counts = _ordered_pair_counts(files, wiki[0])
    cx_receipt, scans = cx.Receipts(), []
    binding = fingerprint((config_sha, implementation, raw_pins, tokenizer, version("pyarrow")))
    ingestion = {k: v for k, v in config.items() if k not in {"out", "selection"}}
    index_binding = fingerprint((ingestion, v2, implementation, raw_pins, tokenizer, version("pyarrow")))
    with leakage_graph(out, checkpoint=checkpoint, resume=resume) as graph:
        db = graph.db
        held = {}
        completed = 0
        indexed = False
        wiki_report = None

        def save():
            if checkpoint:
                state = {"binding": binding, "index_binding": index_binding,
                         "held": held, "receipts": receipts, "lanes": pair_counts,
                         "wiki": wiki_report, "scans": scans, "completed": completed, "indexed": indexed}
                db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (encode(state),))
                db.commit()
                db.execute("BEGIN EXCLUSIVE")
            _progress("checkpoint" if checkpoint else "processed", inputs=completed, indexed=indexed)

        if resume:
            saved = db.execute("SELECT payload FROM progress WHERE id=1").fetchone()
            if not saved:
                raise StageError("missing ingestion checkpoint")
            state = cx._load(saved[0])
            if reselect:
                if not state["indexed"] or state.get("index_binding") != index_binding:
                    raise StageError("incompatible token Base selection index")
            elif state["binding"] != binding:
                raise StageError("checkpoint inputs, config, implementation or environment changed")
            for path, pin in wiki[1]:
                with path.open("rb") as src:
                    cx._verified(src, pin.size, pin.sha256)
            hold = config["holdout"]
            with Path(hold["file"]).open("rb") as src:
                if file_digest(src, "sha256").hexdigest() != hold["sha256"]:
                    raise StageError("checkpoint holdout digest changed")
            held, scans, wiki_report = state["held"], state["scans"], state["wiki"]
            completed, indexed = state["completed"], state["indexed"]
            receipts = {key: Counter(value) for key, value in state["receipts"].items()}
            for source, lanes in state["lanes"].items():
                pair_counts[source].update(lanes)
            _progress("resuming", inputs=completed, indexed=indexed)
        else:
            if not checkpoint:
                db.execute("PRAGMA temp_store=FILE")
            db.execute("CREATE TABLE progress(id INTEGER PRIMARY KEY, payload TEXT)")
            db.execute("""CREATE TABLE fitting(obs TEXT PRIMARY KEY, source TEXT, pair TEXT, tier TEXT,
                          rank INTEGER, merged INTEGER, id TEXT, payload TEXT) WITHOUT ROWID""")
            _progress("holdouts")
            held = pinned_holdouts(graph, config["holdout"])
            held["pinned_raw_rows_by_scope"] = raw_holdouts(graph, files, root)
            save()

        def observe(sides, provenance, constituent_sides):
            node = fingerprint(("observed-span", sides, provenance))
            graph._link(node, _observation_aliases(sides, provenance, constituent_sides))
            return node

        def ingest(source, sides, origin, evidence, provenance, merged, constituent_sides):
            obs = observe(sides, provenance, constituent_sides)
            receipt = receipts[source]
            receipt["observed"] += 1
            measured = counts((side["text"] for side in sides), counter)
            row = _record(source, sides, origin, evidence, provenance, merged, measured)
            lane = pair_counts[source][row["pair"]]
            if row["tier"] is None:
                receipt["over_8192_excluded"] += 1
                return
            hard, flags = _assess(row, v2=v2)
            receipt.update(f"quality_flag_{reason}" for reason in flags)
            if hard:
                receipt.update(f"quality_exclusion_{reason}" for reason in hard)
                return
            inserted = graph.db.execute("INSERT OR IGNORE INTO fitting VALUES (?,?,?,?,?,?,?,?)",
                                        (obs, source, row["pair"], row["tier"],
                                         max(measured) if not v2 and row["tier"] == "short" and source != cx.SOURCE
                                         else -max(measured), merged, row["id"],
                                         encode(row))).rowcount
            if inserted:
                receipt[f"eligible_{row['tier']}"] += 1
                lane[row["tier"]]["eligible_genuine"] += 1
            else:
                receipt["identical_observation"] += 1

        if not completed:
            offset = receipts[cx.SOURCE]["observed"]
            _progress("wikimedia", skip_previously_ingested=offset)
            stream = wikipedia_sections(wiki, out / f"w-{uuid4().hex}", cx_receipt, v2=v2)
            for item in islice(stream, offset, None):
                ingest(*item)
                observed = receipts[cx.SOURCE]["observed"]
                if observed % 25000 == 0:
                    _progress("wikimedia", **receipts[cx.SOURCE])
                if checkpoint and observed % 250000 == 0:
                    save()
            if not any(receipts[cx.SOURCE][f"eligible_{name}"] for name in BOUNDS):
                raise StageError("zero paired Wikimedia dump sections fit the token and quality policy")
            wiki_report = cx_receipt.report()
            del wiki_report["emitted_rows"], wiki_report["emitted_sha256"]
            completed = 1
            save()
        training = [file for file in files if not excluded_file(file)]
        for file in training[completed - 1:]:
            local = {"source": file.kind, "path": file.path}
            _progress("ingest", **local)
            for item in original_rows(file, file.local(root), config["raw"]["scan"], counter, local, v2=v2):
                ingest(*item)
                if receipts[file.kind]["observed"] % 25000 == 0:
                    _progress("ingest", source=file.kind, **receipts[file.kind])
            scans.append(local)
            completed += 1
            save()

        if not indexed:
            _progress("leakage_closure")
            graph.report()
            columns = "source,tier,pair,rank,merged,id,obs" if v2 else "source,tier,rank,merged,id,obs,pair"
            db.execute(f"CREATE INDEX fitting_rank ON fitting({columns})")
            indexed = True
            save()
        _progress("select_and_pack")
        select = _select
        if v2:
            from .pairwise_token_selection import select_v2
            select = select_v2
        selected, bundles = select(graph, counter, config["selection"], receipts, pair_counts)
        _progress("final_closure", genuine=len(selected), bundles=len(bundles))
        graph.report(refresh=True)
        retained = []
        for node, row in (*selected, *bundles):
            source, name = row["source"], row["tier"]
            if graph.reached(node):
                receipts[source]["selected_quarantined_after_join"] += 1
                continue
            kind = "bundled" if row["origin"] == BUNDLE else "genuine"
            receipts[source][f"retained_{kind}_{name}"] += 1
            pair_counts[source][row["pair"]][name][f"retained_{kind}"] += 1
            retained.append((node, row))
        if any(graph.reached(node) for node, _ in retained):
            raise StageError("final token Base overlaps a protected work or content identity")
        rows = [row for _, row in retained]
    present = {row["source"] for row in rows}
    if cx.SOURCE not in present:
        raise StageError("zero Wikimedia dump rows retained; refusing incomplete token Base")
    if present != set(SOURCES):
        raise StageError(f"no eligible retained rows from required sources: {sorted(set(SOURCES) - present)}")
    for receipt in receipts.values():
        for name, target in config["selection"]["targets"].items():
            retained_count = receipt[f"retained_genuine_{name}"] + receipt[f"retained_bundled_{name}"]
            receipt[f"shortage_{name}"] = max(0, target - retained_count)
        floor = config["selection"].get("min_long_bundles_per_source")
        if floor is not None:
            retained_bundles = receipt.setdefault("retained_bundled_long", 0)
            receipt["shortage_long_bundle_floor"] = max(0, floor - retained_bundles)
    if v2:
        for row in rows:
            receipt = receipts[row["source"]]
            kind = "bundle" if row["origin"] == BUNDLE else "native"
            upper = ((row["length"]["count"] + 511) // 512) * 512
            receipt[f"{kind}_tokens_{upper - 511}_{upper}"] += 1
            if kind == "bundle":
                members = row["provenance"]["members"]
                works = {m["provenance"].get("work_fingerprint") for m in members}
                receipt["bundle_members"] += len(members)
                if len(works) == 1 and None not in works:
                    receipt["single_work_bundles"] += 1
            elif "\n\n" in row["sides"][1]["text"]:
                receipt["native_target_with_paragraphs"] += 1
    for lanes in pair_counts.values():
        for yields in lanes.values():
            for results in yields.values():
                results["available_genuine_not_retained"] = results["available_genuine"] - results["retained_genuine"]
                results["eligible_bundled_not_retained"] = results["eligible_bundled"] - results["retained_bundled"]
    if implementation != _implementation(v2):
        raise StageError("implementation changed during token Base processing")
    return rows, {
        "schema": CONTRACT, "status": "built_not_independently_approved", "config_sha256": config_sha,
        "implementation_sha256": implementation,
        "parquet_reader": {"package": "pyarrow", "version": version("pyarrow")},
        "tokenizer": tokenizer, "tier_rules": {name: list(bounds) for name, bounds in BOUNDS.items()},
        "policies": {"leakage": LEAKAGE_POLICY, "cleaning": CLEANING_VERSION, "selection": config["selection"]},
        "training_sources": list(SOURCES), "raw_inventory_sha256": config["raw"]["inventory_sha256"],
        "raw_inputs": raw_pins, "original_parsers": scans, "holdout": held | {"final_selected_overlaps": 0},
        "wikimedia_capture_sha256": config["wikimedia"]["capture_sha256"], "wikimedia_scan": wiki_report,
        "source_eligibility": receipts, "ordered_pair_yields": pair_counts,
    }


def _row_pin(rows, counter, dest=None):
    digest, size, row_ids, member_ids, sources = sha256(), 0, set(), set(), set()
    for row, line in rows:
        if len(line) > MAX_ROW:
            raise StageError("oversized final token Base row")
        _validate_row(row, counter, member_ids)
        key = row["id"]
        if key in row_ids:
            raise StageError("duplicate final token Base row identity")
        row_ids.add(key)
        sources.add(row["source"])
        digest.update(line)
        size += len(line)
        if dest is not None:
            dest.write(line)
    if row_ids & member_ids:
        raise StageError("bundle member retained elsewhere as a standalone token Base row")
    if sources != set(SOURCES):
        raise StageError("final token Base artifact must contain all seven sources")
    return {"file": ROWS, "sha256": digest.hexdigest(), "rows": len(row_ids), "bytes": size}


def _read_rows(path):
    if path.is_symlink() or not path.is_file():
        raise StageError("token Base rows must be a regular local file")
    with path.open("rb") as src:
        for line in iter(lambda: src.readline(MAX_ROW + 1), b""):
            if len(line) > MAX_ROW:
                raise StageError("oversized final token Base row")
            yield cx._load(line), line


def _encoded_rows(rows):
    return ((row, (encode(row) + "\n").encode()) for row in rows)


def _run(config_path, action, manifest_sha=None, *, resume=False, keep_index=False, reuse_index=None):
    config, config_sha = config_settings(config_path)
    out = Path(config["out"])
    if (keep_index or reuse_index) and "packing_targets" not in config["selection"]:
        raise StageError("index caching requires v2 packing")
    if keep_index and (action != "verify" or (out / "selection.sqlite").exists()):
        raise StageError("only a fresh successful verification can publish an index")
    if reuse_index:
        if action != "build" or resume or reuse_index.name != "selection.sqlite" or reuse_index.is_symlink():
            raise StageError("reuse requires a fresh build and a verified selection index")
        cx.private_workspace(reuse_index.parent)
        with reuse_index.open("rb") as src:
            if file_digest(src, "sha256").hexdigest() != reuse_index.with_suffix(".sha256").read_text().strip():
                raise StageError("selection index digest mismatch")
    counter, tokenizer = tokenizer_input(config)
    expected = None
    if action == "verify":
        cx.private_workspace(out)
        expected_bytes = pinned_json(out / MANIFEST, manifest_sha)
        expected = cx._load(expected_bytes)
        if (expected.get("schema") != CONTRACT or expected.get("config_sha256") != config_sha
                or expected.get("status") != "built_not_independently_approved"):
            raise StageError("token Base manifest does not bind this exact config and build contract")
        if _row_pin(_read_rows(out / ROWS), counter) != expected.get("output"):
            raise StageError("token Base artifact bytes differ from the pinned manifest")
    elif resume:
        cx.private_workspace(out)
        if cx._unlinked_info(out / MANIFEST) is not None:
            raise StageError("completed Base cannot be resumed; run verify")
    else:
        if cx._unlinked_info(out) is not None:
            raise StageError("token Base output directory must be new")
        cx.private_workspace(out.parent)
        cx._create_private_dir(out)
        cx.private_workspace(out)
    checkpoint = out / f".{action}.sqlite" if "packing_targets" in config["selection"] else None
    if resume and not checkpoint:
        raise StageError("resume requires the v2 packing policy")
    rows, manifest = _plan(config, config_sha, out, counter, tokenizer, checkpoint=reuse_index or checkpoint,
                           resume=resume or bool(reuse_index), reselect=bool(reuse_index))
    _progress("validate_output", rows=len(rows))
    if expected is not None:
        manifest["output"] = _row_pin(_encoded_rows(rows), counter)
        if (encode(manifest) + "\n").encode() != expected_bytes:
            raise StageError("token Base replay from pinned evidence differs from the artifact or manifest")
        if checkpoint and keep_index:
            with checkpoint.open("rb") as src:
                digest = file_digest(src, "sha256").hexdigest()
            with _private_open(out / "selection.sha256") as dest:
                dest.write((digest + "\n").encode())
            checkpoint.replace(out / "selection.sqlite")
            _sync_directory(out)
        elif checkpoint:
            checkpoint.unlink()
        return manifest_sha, manifest["output"]
    temp_rows = out / f".{uuid4().hex}.rows"
    with _private_open(temp_rows) as dest:
        manifest["output"] = _row_pin(_encoded_rows(rows), counter, dest)
        dest.flush()
        os.fsync(dest.fileno())
    if _row_pin(_read_rows(temp_rows), counter) != manifest["output"]:
        raise StageError("written token Base did not match calculated row count, bytes and SHA-256")
    payload = (encode(manifest) + "\n").encode()
    temp_manifest = out / f".{uuid4().hex}.manifest"
    with _private_open(temp_manifest) as dest:
        dest.write(payload)
        dest.flush()
        os.fsync(dest.fileno())
    temp_rows.replace(out / ROWS)
    temp_manifest.replace(out / MANIFEST)
    _sync_directory(out)
    if checkpoint and not reuse_index:
        checkpoint.unlink()
    return sha256(payload).hexdigest(), manifest["output"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("build", "verify"):
        command = actions.add_parser(action)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--resume", action="store_true", help="resume this action's matching v2 checkpoint")
        if action == "verify":
            command.add_argument("--manifest-sha256", required=True)
            command.add_argument("--keep-index", action="store_true", help="retain verified ingestion for reselection")
        else:
            command.add_argument("--reuse-index", type=Path, help="reselect from a verified private selection.sqlite")
    args = parser.parse_args(argv)
    try:
        digest, output = _run(args.config, args.action, getattr(args, "manifest_sha256", None), resume=args.resume,
                              keep_index=getattr(args, "keep_index", False), reuse_index=getattr(args, "reuse_index", None))
    except (ImportError, KeyError, OSError, RuntimeError, StageError, TypeError, ValueError, sqlite3.Error) as exc:
        import traceback
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        parser.exit(1, f"token Base {args.action} failed at {Path(frame.filename).name}:{frame.lineno}: {exc}\n")
    print(encode({"action": args.action, "manifest_sha256": digest, "output": output}))


if __name__ == "__main__":
    main()
