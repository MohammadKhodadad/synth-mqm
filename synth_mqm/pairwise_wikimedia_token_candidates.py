"""Offline private discovery of direct Wikimedia CX token-length candidates."""

import argparse
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from . import pairwise_wikimedia as cx
from .pairwise_final_leakage import LEAKAGE_POLICY, _content, leakage_graph, work_aliases
from .pairwise_final_pipeline import pinned_json
from .pairwise_negatives import Jsonl, StageError, _matches_jsonl, _private_open, _sync_directory, encode, fingerprint
from .pairwise_token_lengths import (
    BOUNDS,
    bind_revision_sections,
    bundle_passages,
    join_pairs,
    load_tokenizer,
    marker_free_bundle,
    pack_surplus,
    split_aligned,
    tier,
)
from .pairwise_token_lengths import counts as _counts

CONTRACT = "private-wikimedia-token-pair-candidates-v1"
TARGETS = {"short": 1000, "medium": 1000, "long": 3000}
MAX_BUNDLES = 2000
BOUNDARY = "\n\n[WIKIMEDIA_CX_CANDIDATE_BOUNDARY]\n\n"
SCOPES = ("multi_eurlex_dev_test", "opus100_test", "wmt24pp_all")
RECEIPT_FILE = "PRIVATE-CANDIDATE-ONLY-receipt.json"
CANDIDATE_FILE = "PRIVATE-CANDIDATE-ONLY-wikimedia-token-pairs.jsonl"


def _native_texts(run):
    return join_pairs([section[4] for section in run], " ")


def _chunks(run, texts, counts, count_tokens, receipt, lane):
    if max(counts) > BOUNDS["long"][1]:
        receipt.add("revision_run_over_8192", lane)
    yield from split_aligned(run, texts, counts, count_tokens, texts_of=lambda section: section[4],
                             on_overflow=lambda: receipt.add("aligned_section_over_8192", lane))


def _sides(lane, texts):
    return [{"language": lang, "role": role, "text": text} for lang, role, text in
            zip(lane, ("original_source", "published_target"), texts, strict=True)]


def _candidate(candidate_id, lane, split, sides, counts, kind, missing, provenance):
    return {
        "candidate_contract": CONTRACT, "candidate_id": candidate_id, "candidate_only": True,
        "production_eligible": False, "approval": "not_reviewed_for_production",
        "candidate_source": cx.SOURCE, "direction": lane, "proposed_split": split, "kind": kind,
        "token_tier": tier(max(counts)), "token_length": {"sides": counts, "longer": max(counts)},
        "sections_missing_human_corroboration": missing,
        "sides": sides, "revision_provenance": provenance,
    }


def _native_candidates(db, inventory, pins, evidence_sha256, receipt, count_tokens, graph):
    for lane, tid, run, source, target, keys, meta, captures in cx._revision_runs(
        db, inventory, receipt, private_discovery=True,
    ):
        pin = pins[run[0][2]]
        texts = _native_texts(run)
        source_run_id = fingerprint((CONTRACT, "revision_run", lane, tid, [section[1] for section in run]))
        # Connect even oversized/otherwise unselected content before potentially discarding an alias bridge.
        provenance = cx._revision_provenance(tid, run, source, target, keys, meta, pin,
                                             inventory.sha256, evidence_sha256, captures, tuple(zip(lane, texts, strict=True)))
        aliases = work_aliases(provenance) | _content(_sides(lane, texts))
        for section in run:
            aliases.update(_content(_sides(lane, section[4])))
            receipt.add(f"section_{section[6]}", lane)
        graph._link(source_run_id, aliases)
        chunks = _chunks(run, texts, _counts(texts, count_tokens), count_tokens, receipt, lane)
        for chunk, chunk_texts, counts in chunks:
            identity = fingerprint((CONTRACT, source_run_id, [section[1] for section in chunk]))
            sides = _sides(lane, chunk_texts)
            proof = cx._revision_provenance(tid, chunk, source, target, keys, meta, pin,
                                            inventory.sha256, evidence_sha256, captures,
                                            tuple(zip(lane, chunk_texts, strict=True)))
            bind_revision_sections(proof, (section[4] for section in chunk))
            row = _candidate(identity, "-".join(lane), "train", sides, counts, "native",
                             sum(section[7] is None for section in chunk), proof)
            graph._link(identity, {source_run_id} | _content(sides), appended=True)
            receipt.add(f"native_discovered_{row['token_tier']}", lane)
            yield row


def _span_keys(row):
    provenance = row["revision_provenance"]
    detail = provenance["source_detail"]
    articles = (detail["original_source"], detail["published_target"])
    positions = {(article["language"], article["page_id"], article["revision_id"], position)
                 for section in provenance["constituents"]
                 for article, (start, end) in zip(articles, section["spans"], strict=True)
                 for position in range(start, end)}
    positions.update(("exact_page_pair_section", section["exact_page_pair_section_sha256"])
                     for section in provenance["constituents"] if "exact_page_pair_section_sha256" in section)
    return positions


def _rank(row, *, short=False):
    length = row["token_length"]["longer"]
    return (row["sections_missing_human_corroboration"] != 0, length if short else -length, row["candidate_id"])


def _make_bundle(members, sides, counts):
    keys = [member["candidate_id"] for member in members]
    offsets = [0, 0]
    metadata = []
    for member in members:
        spans = []
        for index, side in enumerate(member["sides"]):
            end = offsets[index] + len(side["text"])
            spans.append([offsets[index], end])
            offsets[index] = end + len(BOUNDARY)
        metadata.append({"candidate_id": member["candidate_id"], "output_char_spans": spans,
                         "revision_provenance": member["revision_provenance"]})
    return _candidate(
        fingerprint((CONTRACT, "bundle", keys, BOUNDARY)), members[0]["direction"], members[0]["proposed_split"],
        sides, counts, "merged_noncontiguous",
        sum(member["sections_missing_human_corroboration"] for member in members),
        {"boundary": BOUNDARY, "members": metadata},
    )


def _select(native, count_tokens, receipt, targets, cap):
    by_tier = defaultdict(list)
    for row in native:
        by_tier[row["token_tier"]].append(row)
    spans, content = set(), set()
    selected, pool = [], defaultdict(list)
    tally = Counter()

    for name in ("long", "medium", "short"):
        for row in sorted(by_tier[name], key=lambda row: _rank(row, short=(name == "short"))):
            group = row["direction"], row["proposed_split"]
            lane = group[0].split("-")
            if name != "short" and tally[name] >= targets[name]:
                receipt.add(f"native_{name}_quota_surplus", lane)
                continue
            identity = (group, tuple(side["text"] for side in row["sides"]))
            positions = _span_keys(row)
            if spans & positions or identity in content:
                receipt.add("native_overlap_or_duplicate", lane)
                continue
            spans.update(positions)
            content.add(identity)
            if tally[name] < targets[name]:
                selected.append(row)
                tally[name] += 1
            else:
                pool[group].append(row)

    used = set()
    bundles = []
    packed = pack_surplus(
        pool, count_tokens, {name: targets[name] - tally[name] for name in ("long", "medium")}, cap,
        separator=BOUNDARY, counts_of=lambda row: row["token_length"]["sides"],
        texts_of=lambda row: tuple(side["text"] for side in row["sides"]),
        key_of=lambda row: row["candidate_id"], rank=_rank,
        on_overflow=lambda name, group: receipt.add(f"bundle_{name}_trial_over_limit", group[0].split("-")),
    )
    for (direction, _), members, texts, counts in packed:
        bundles.append(_make_bundle(members, _sides(direction.split("-"), texts), counts))
        used.update(row["candidate_id"] for row in members)
    for (direction, _), members in pool.items():
        receipt.add("unused_surplus_short", direction.split("-"),
                    sum(member["candidate_id"] not in used for member in members))
    return selected, bundles


def _build(out, inventory, dumps, evidence, evidence_sha256, holdout, count_tokens, tokenizer, review_sha256,
           *, targets=None, cap=MAX_BUNDLES):
    targets = TARGETS if targets is None else targets
    receipt = cx.Receipts()
    with leakage_graph(out) as graph:
        held = graph.add_inventory(holdout)
        with cx._scan_inventory(inventory, dumps, evidence, evidence_sha256, out / "cx-private-scan", receipt) as (
            db, pins
        ):
            native = list(_native_candidates(db, inventory, pins, evidence_sha256, receipt, count_tokens, graph))
        receipt.complete = True
        graph.report()
        available = []
        for row in native:
            if graph.reached(row["candidate_id"]):
                receipt.add("native_work_or_content_holdout_overlap", row["direction"].split("-"))
            else:
                available.append(row)
        selected, bundles = _select(available, count_tokens, receipt, targets, cap)
        if bundles:
            for row in bundles:
                members = row["revision_provenance"]["members"]
                sides = row["sides"]
                passages = bundle_passages(sides, members, BOUNDARY)
                graph._link(row["candidate_id"], _content(sides) | _content(marker_free_bundle(sides, passages))
                            | {member["candidate_id"] for member in members})
            graph.report(refresh=True)
        rows = []
        for row in (*selected, *bundles):
            if graph.reached(row["candidate_id"]):
                receipt.add("selected_holdout_overlap_after_join", row["direction"].split("-"))
            else:
                rows.append(row)

    counts = {kind: dict.fromkeys(BOUNDS, 0) for kind in ("native", "merged_noncontiguous")}
    for row in rows:
        counts[row["kind"]][row["token_tier"]] += 1
        lane = row["direction"].split("-")
        receipt.add(f"selected_{row['kind']}_{row['token_tier']}", lane)
        if missing := row["sections_missing_human_corroboration"]:
            receipt.add("selected_sections_missing_human_corroboration", lane, missing)

    with ExitStack() as stack:
        writer = Jsonl(stack, out / CANDIDATE_FILE)
        for row in rows:
            writer.write(row)
        writer.handle.flush()
        os.fsync(writer.handle.fileno())
    output = {"file": CANDIDATE_FILE, "sha256": writer.digest.hexdigest(), "rows": writer.count, "bytes": writer.size}
    if not _matches_jsonl(out / CANDIDATE_FILE, output):
        raise StageError("candidate rows did not match calculated SHA-256, count and bytes")
    scan = receipt.report()
    del scan["emitted_rows"], scan["emitted_sha256"]
    result = {
        "candidate_contract": CONTRACT, "candidate_only": True, "production_eligible": False,
        "approval": "not_reviewed_for_production", "completed": True,
        "tokenizer": tokenizer, "tier_rules": BOUNDS, "targets": targets, "max_new_bundles": cap,
        "selected_by_kind": counts,
        "shortages": {name: max(0, target - sum(by_tier[name] for by_tier in counts.values()))
                      for name, target in targets.items()},
        "holdout": held | {"policy": LEAKAGE_POLICY},
        "cx_inventory_pins_sha256": review_sha256, "discovery_scan": scan, "candidate_rows": output,
    }
    payload = (encode(result) + "\n").encode()
    with _private_open(out / RECEIPT_FILE) as dest:
        dest.write(payload)
        dest.flush()
        os.fsync(dest.fileno())
    _sync_directory(out)
    return result, sha256(payload).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "dump-dir", "index-file", "evidence-file", "inventory-pins-file", "holdout-file",
                 "tokenizer-snapshot"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("inventory-pins-sha256", "holdout-sha256", "tokenizer-revision", "tokenizer-sha256",
                 "tokenizers-version"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    try:
        review = cx._load(pinned_json(args.inventory_pins_file, args.inventory_pins_sha256))
        inventory = cx.parse_inventory(review["release"], pinned_json(args.index_file, review["index_sha256"]))
        if (set(review["dumps"]) != inventory.sizes.keys()
                or not all(cx._sha(value) for value in review["dumps"].values())
                or not cx._sha(review["evidence_sha256"])):
            raise ValueError("inventory pins must cover every selected dump and the reviewed evidence JSONL")
        dumps = [(args.dump_dir / name, cx.DumpPin(inventory.release, name, size, review["dumps"][name]))
                 for name, size in inventory.sizes.items()]
        count_tokens, tokenizer = load_tokenizer(args.tokenizer_snapshot, args.tokenizer_revision,
                                                 args.tokenizer_sha256, args.tokenizers_version)
        if cx._unlinked_info(args.out) is not None:
            raise ValueError("candidate output directory must be new")
        cx.private_workspace(args.out.parent)
        cx._create_private_dir(args.out)
        cx.private_workspace(args.out)
        holdout = {"file": args.holdout_file, "sha256": args.holdout_sha256, "required_scopes": SCOPES}
        report, receipt_hash = _build(args.out, inventory, dumps, args.evidence_file, review["evidence_sha256"],
                                      holdout, count_tokens, tokenizer, args.inventory_pins_sha256)
    except (KeyError, OSError, RuntimeError, StageError, TypeError, ValueError) as exc:
        parser.exit(1, f"private Wikimedia candidate build failed: {exc}\n")
    print(encode({"candidate_only": True, "receipt_sha256": receipt_hash, "shortages": report["shortages"],
                  "selected_by_kind": report["selected_by_kind"], "rows": report["candidate_rows"]["rows"]}))


if __name__ == "__main__":
    main()
