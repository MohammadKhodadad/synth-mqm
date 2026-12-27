"""Offline source append, Base approval and Hugging Face staging for the final run."""

import json
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .pairwise_final_base import normalize
from .pairwise_final_bundles import long_bundle_policy, short_pairs
from .pairwise_final_leakage import LEAKAGE_POLICY, leakage_graph
from .pairwise_mqm import _write_json
from .pairwise_mqm_cohort import _verified_rows
from .pairwise_negatives import (
    DIGEST,
    INTERNAL,
    Jsonl,
    StageError,
    _prepare_out,
    _private_open,
    _sync_directory,
    encode,
    fingerprint,
)


def pinned_json(path, expected):
    if path.is_symlink() or not path.is_file() or not isinstance(expected, str) or not DIGEST.fullmatch(expected):
        raise StageError("a reviewed input requires a regular local file and exact SHA-256")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise StageError("reviewed input differs from its SHA-256")
    return data


def output_pins(manifest, manifest_sha):
    output = manifest["output"]
    return {"manifest_sha256": manifest_sha, "rows_sha256": output["sha256"],
            "rows": output["rows"], "bytes": output["bytes"]}


def _append_policy(pipeline):
    return {key: pipeline[key] for key in ("original_base", "source_imports", "holdout_inventory")} | {
        "leakage_policy": LEAKAGE_POLICY, "long_bundle_policy": long_bundle_policy(pipeline["long_bundle_policy"]),
    }


def require_current_leakage_policy(receipt):
    if receipt.get("leakage_policy") != LEAKAGE_POLICY:
        raise StageError("obsolete leakage policy: rebuild the expanded Base in a fresh directory and approve it anew")


def _global_voices(settings, protected):
    from . import pairwise_global_voices as gv

    reviewed = json.loads(pinned_json(Path(settings["review_file"]), settings["review_sha256"]))
    if settings["max_groups_per_pair"] is not None:
        raise StageError("Global Voices promotion must scan every selected group without a discovery cap")
    reviews = {
        key: gv.ExcerptReview(**(value | {"source": gv.Publication(**value["source"]),
                                         "target": gv.Publication(**value["target"])}))
        for key, value in reviewed["reviews"].items()
    }
    receipt = {}
    rows = gv.iter_candidates(Path(settings["cache_dir"]), receipt, pairs=settings["pairs"], fetch=False,
                              expected_sha256=reviewed["inputs"], reviews=reviews,
                              holdout_work_fingerprints=protected, max_groups_per_pair=settings["max_groups_per_pair"])
    def report():
        expected = set(settings["pairs"] if settings["pairs"] is not None else gv.LINK_BYTES)
        if {stats["opus_pair"] for stats in receipt["pairs"].values()} != expected:
            raise StageError("Global Voices receipt does not cover the configured inventory lanes")
        return receipt

    return rows, report


def _wikimedia(settings, protected, scratch):
    from . import pairwise_wikimedia as wm

    pinned = json.loads(pinned_json(Path(settings["inventory_pins_file"]), settings["inventory_pins_sha256"]))
    inventory = wm.parse_inventory(pinned["release"], pinned_json(Path(settings["index_file"]), pinned["index_sha256"]))
    if pinned["dumps"].keys() != inventory.sizes.keys():
        raise StageError("reviewed Wikimedia dump pins must cover the entire selected inventory")
    directory = Path(settings["dump_dir"])
    dumps = [(directory / name, wm.DumpPin(inventory.release, name, size, pinned["dumps"][name]))
             for name, size in inventory.sizes.items()]
    receipt = wm.Receipts()

    def rows():
        wm.private_workspace(scratch.parent, create=True)
        try:
            yield from wm.iter_candidates(inventory, dumps, Path(settings["evidence_file"]), pinned["evidence_sha256"],
                                          scratch=scratch, receipts=receipt, protected_work_keys=protected)
        finally:
            scratch.parent.rmdir()

    return rows(), receipt.report


def append_base(source, output, pipeline):
    if output.is_symlink() or output.resolve().is_relative_to(source.resolve().parent):
        raise StageError("expanded Base must be separate from the immutable original Base")
    _prepare_out(output)
    policy = _append_policy(pipeline)
    bundle_policy = policy["long_bundle_policy"]
    identity = fingerprint(policy)
    target = output / "manifest.json"
    if target.is_symlink():
        raise StageError("expanded Base manifest may not be a symbolic link")
    if target.exists():
        payload = target.read_bytes()
        saved = json.loads(payload)
        approve_base(target, sha256(payload).hexdigest(), pipeline)
        return saved
    if any(output.iterdir()):
        raise StageError("rebuild the expanded Base in a fresh, empty directory")
    base_pins = policy["original_base"]
    seen, counts, original_holdout_rows = set(), Counter(), 0
    part = output / f".append-{uuid4().hex}.part"
    try:
        with ExitStack() as stack:
            writer = Jsonl(stack, part)
            graph = stack.enter_context(leakage_graph(output))
            eligible = stack.enter_context(short_pairs(output, bundle_policy["max_per_source"]))
            holdouts = graph.add_inventory(policy["holdout_inventory"])
            for row in _verified_rows(source, base_pins):
                seen.add(row["id"])
                original_holdout_rows += row["split"] != "train"
                graph.add(row)
                eligible.add(row)
                counts[row["source"]] += 1
                writer.write(row)
            settings = policy["source_imports"]
            receipts = {}
            for name, stream in (
                ("global_voices", lambda: _global_voices(settings["global_voices"], ())),
                ("wikimedia_cx", lambda: _wikimedia(settings["wikimedia_cx"], (),
                                                     output / f".wikimedia-{uuid4().hex}" / "import")),
            ):
                rows, report = stream()
                stack.callback(rows.close)
                imported, digest = 0, sha256()
                for row in rows:
                    if row["source"] != name or row["split"] != "train" or row["id"] in seen:
                        raise StageError("source append would replace a row or add an unexpected source or split")
                    normalize(row)  # Verify exact directed roles and lane before publication.
                    graph.add(row, appended=True)
                    eligible.add(row)
                    seen.add(row["id"])
                    writer.write(row)
                    digest.update((encode(row) + "\n").encode("utf-8"))
                    imported += 1
                receipt = report()
                if not imported or not receipt.get("complete"):
                    raise StageError(f"{name} import did not verify a complete, nonempty approved append")
                if name == "global_voices" and (
                    not receipt.get("full_scan") or not receipt.get("content_pins_verified")
                    or not receipt["pairs"] or any(not stats.get("fully_scanned") or stats.get("group_cap_truncated")
                                                  for stats in receipt["pairs"].values())
                    or imported != receipt["emitted_rows"] or receipt["emitted_sha256"] != digest.hexdigest()
                ):
                    raise StageError("Global Voices promotion requires exhaustive, verified lane receipts and exact rows")
                if name == "wikimedia_cx" and imported != sum(
                    receipt["counts"].get(f"candidate_{tier}_{origin}", 0)
                    for tier in ("short", "medium", "long") for origin in ("native", "contiguous")
                ):
                    raise StageError("Wikimedia emitted counts differ from the import receipt")
                receipts[name] = {"rows": imported, "sha256": digest.hexdigest(), "receipt": receipt}
                counts[name] += imported
            bundle_counts = Counter()
            for row in eligible.bundles():
                if row["id"] in seen:
                    raise StageError("independent long bundle would replace an approved pair")
                seen.add(row["id"])
                graph.add(row, appended=True)
                writer.write(row)
                bundle_counts[row["source"]] += 1
            counts.update(bundle_counts)
            holdouts |= graph.report() | {"protected_original_rows": original_holdout_rows}
            if holdouts["appended_holdout_suspect_count"] or holdouts["original_train_holdout_suspect_count"]:
                _write_json(output, "append-blocked.json", {"reason": "work_or_content_holdout_overlap",
                                                          "leakage_policy": LEAKAGE_POLICY, "holdouts": holdouts})
                raise StageError("source append would overlap reviewed holdouts; inspect the private suspect receipt")
            artifact = writer.publish(output, "pairs")
        manifest = {"stage": "clean_merge", "schema_version": 2, "release_status": INTERNAL, "output": artifact,
                    "original_base": base_pins, "append_policy_sha256": identity,
                    "leakage_policy": LEAKAGE_POLICY,
                    "rows_by_source": dict(counts), "source_imports": receipts, "holdouts": holdouts,
                    "long_bundles": {"policy": bundle_policy, "rows_by_source": dict(bundle_counts)}}
        _write_json(output, "manifest.json", manifest)
        return manifest
    finally:
        part.unlink(missing_ok=True)


def approve_base(base, digest, pipeline, *, verify_rows=True):
    manifest = json.loads(pinned_json(base, digest))
    require_current_leakage_policy(manifest)
    policy = _append_policy(pipeline)
    if (manifest.get("original_base") != pipeline["original_base"]
            or set(manifest.get("source_imports", {})) != set(pipeline["source_imports"])
            or manifest.get("holdouts", {}).get("appended_holdout_suspect_count") != 0
            or manifest.get("holdouts", {}).get("original_train_holdout_suspect_count") != 0
            or manifest.get("long_bundles", {}).get("policy") != policy["long_bundle_policy"]
            or manifest.get("append_policy_sha256") != fingerprint(policy)):
        raise StageError("reviewed Base must be the expanded output of this exact import configuration")
    pins = output_pins(manifest, digest)
    if verify_rows:
        for _ in _verified_rows(base, pins):
            pass
    return pins


def _fields(value, keys):
    return {key: value[key] for key in keys if key in value}


def _public_triplet(row, *, reviewed_attribution=None):
    # Only exact public attribution and hash identifiers cross the private staging boundary.
    detail = row.get("provenance", {}).get("source_detail", {})
    source = row.get("source_kind")
    if reviewed_attribution is not None:
        attribution = reviewed_attribution
    elif source == "global_voices":
        attribution = _fields(detail, ("license", "license_url", "canonical_work_url", "review_key",
                                       "direction_evidence_sha256", "human_evidence_sha256", "rights_evidence_sha256"))
        for role in ("source_publication", "target_publication"):
            attribution[role] = _fields(detail[role], ("language", "canonical_url", "authors", "translators", "published_at"))
    elif source == "wikimedia_cx":
        attribution = _fields(detail, ("translation_id", "inventory_sha256", "evidence_sha256", "dump_sha256"))
        for role in ("original_source", "published_target"):
            attribution[role] = _fields(detail[role], ("language", "page_id", "revision_id", "revision_url",
                                                      "article_url", "history_url", "license", "license_url", "evidence_sha256"))
        attribution["section_corroboration"] = [
            _fields(section["human_corroboration"], ("method", "evidence_sha256"))
            for section in row["provenance"]["constituents"] if section.get("human_corroboration")
        ]
    else:
        attribution = _fields(row.get("provenance", {}), ("repo", "revision", "path"))
        attribution.update(_fields(detail, ("celex_id",)))
    output = _fields(row, ("triplet_id", "pair_id", "pair", "tier", "split", "work_fingerprint", "source_kind",
                           "orientation", "comparison_orientation", "score_denominator", "label_status", "preference",
                           "relation", "plan_sha256", "rights_status", "target_language", "original_target_role"))
    output["attribution"] = attribution
    output["source"] = _fields(row.get("source", {}), ("text", "language", "role"))
    for role in ("positive", "negative"):
        candidate = row[role]
        output[role] = _fields(candidate, ("candidate_id", "text", "language", "role", "label_status", "method", "family",
                                           "slot", "strength", "annotation", "judge_request_sha256"))
        if candidate.get("edits"):
            output[role]["edits"] = [_fields(edit, ("start", "end", "replacement")) for edit in candidate["edits"]]
    return output


def _public_url(value):
    if any(char.isspace() or ord(char) < 32 for char in value):
        return False
    try:
        url = urlsplit(value)
        return url.scheme == "https" and bool(url.hostname) and url.username is None and url.password is None
    except ValueError:
        return False


def _mqm_attribution(path, approved_sha, manifest):
    if not approved_sha:
        raise StageError("scored HF staging requires an explicit digest-bound export rights receipt")
    reviewed = json.loads(pinned_json(path, approved_sha))
    if (reviewed.keys() != {"stage", "plan_sha256", "triplets_sha256", "pairs"}
            or reviewed["stage"] != "pairwise-final-mqm-export-rights-v1"
            or reviewed["plan_sha256"] != manifest["plan_sha256"]
            or reviewed["triplets_sha256"] != manifest["artifacts"]["triplets"]["sha256"]
            or not isinstance(reviewed["pairs"], dict) or not reviewed["pairs"]):
        raise StageError("the reviewed rights receipt does not bind this exact scored triplet artifact and plan")
    for pair, credit in reviewed["pairs"].items():
        if (not DIGEST.fullmatch(pair) or not isinstance(credit, dict)
                or credit.keys() != {"license", "license_url", "source_url", "attribution"}
                or any(not isinstance(value, str) or not value.strip() or not value.isprintable() for value in credit.values())
                or not all(_public_url(credit[key]) for key in ("license_url", "source_url"))):
            raise StageError("scored HF staging requires valid, public per-pair license and attribution")
    return reviewed["pairs"]


def export_hf(out, destination, manifest, settings, verified_training, *, synthetic_approval=None, mqm_rights_approval=None):
    synthetic = manifest["stage"] == "pairwise-final-synthetic-v1"
    if (settings["format"] != "jsonl" or settings["visibility"] != "private" or settings["publish"]
            or not synthetic and manifest["status"] != "complete"):
        raise StageError("HF staging requires a complete verified build; network publication is disabled")
    if synthetic and synthetic_approval != manifest["artifact"]["sha256"]:
        raise StageError("synthetic HF staging requires an explicit approval of the exact private triplet hash")
    rights = None
    if not synthetic:
        rights = _mqm_attribution(Path(settings["rights_receipt_file"]), mqm_rights_approval, manifest)
        settings = {key: value for key, value in settings.items() if key != "rights_receipt_file"}
    if any((destination.is_symlink(), destination.resolve().is_relative_to(out.resolve()),
            out.resolve().is_relative_to(destination.resolve()))):
        raise StageError("use a separate private HF staging directory")
    _prepare_out(destination)
    members = {path.name for path in destination.iterdir()}
    chosen = synthetic_approval if synthetic else manifest["plan_sha256"]
    if members:
        previous_path = destination / "manifest.json"
        if previous_path.is_symlink() or not previous_path.is_file():
            raise StageError("use an empty or previously validated HF staging directory")
        prev = json.loads(previous_path.read_bytes())
        if (prev.get("approved_input_sha256") != chosen or prev.get("settings") != settings
                or prev.get("rights_receipt_sha256") != mqm_rights_approval
                or prev.get("source_artifact_sha256") != (manifest["artifact"]["sha256"] if synthetic
                                                         else manifest["artifacts"]["triplets"]["sha256"])
                or members != {"manifest.json", "README.md", prev.get("training", {}).get("file")}):
            raise StageError("existing HF staging files do not belong to this exact dataset")
    part = destination / f".train-{uuid4().hex}.part"
    split_omissions = 0
    try:
        with ExitStack() as stack:
            writer = Jsonl(stack, part)
            input_digest, covered_pairs = sha256(), set()
            with verified_training.open("rb") as src:
                for line in src:
                    input_digest.update(line)
                    row = json.loads(line)
                    if synthetic:
                        if row["rights_status"] == "unverified_for_export":
                            continue
                        if row["split"] != "train":
                            split_omissions += 1
                            continue
                        if row["preference"] is not None or not all(
                            row[role]["annotation"]["status"] == "unscored" for role in ("positive", "negative")
                        ):
                            raise StageError("synthetic staging requires unscored rights-verified non-preference rows")
                    elif (row["relation"] not in {"unchanged_lower_penalty", "tie", "reversal"}
                          or row["source_kind"] != "multi_eurlex" or row["split"] != "train"
                          or bool(row["preference"]) != (row["relation"] == "unchanged_lower_penalty")
                          or not all(row[role]["annotation"]["status"] == "scored" for role in ("positive", "negative"))):
                        raise StageError("MQM staging requires valid scored triplets and supported preferences only")
                    if rights is not None:
                        pair = row["pair_id"]
                        if pair not in rights:
                            raise StageError("scored export rights do not cover every exported pair")
                        covered_pairs.add(pair)
                    writer.write(_public_triplet(row, reviewed_attribution=None if rights is None else rights[pair]))
            if not writer.count:
                raise StageError("no rights-verified complete triplets are eligible for this HF staging dataset")
            if rights is not None and (input_digest.hexdigest() != manifest["artifacts"]["triplets"]["sha256"]
                                       or writer.count != manifest["artifacts"]["triplets"]["rows"]
                                       or covered_pairs != rights.keys()):
                raise StageError("scored export rights and triplet artifact do not match the verified coverage")
            artifact = writer.publish(destination, "train")
        if synthetic:
            omitted = manifest["rights_status_counts"].get("unverified_for_export", 0)
            if artifact["rows"] + omitted + split_omissions != manifest["artifact"]["rows"]:
                raise StageError("rights-reviewed staging differs from the verified synthetic counts")
            description = "Unscored, rights-verified rule variants; synthetic evidence is not preference gold."
        else:
            omitted = 0
            description = ("Blind machine-scored MultiEURLEX triplets with reviewed per-pair rights and attribution; "
                           "ties and reversals carry no preference.")
        card = ("---\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n"
                f"    path: {artifact['file']}\n---\n\n# Pairwise Final v1\n\n"
                f"{description}\nPrivate staging only; not cleared for publication.\n")
        card_data = card.encode("utf-8")
        card_part = destination / f".readme-{uuid4().hex}.part"
        try:
            with _private_open(card_part) as dest:
                dest.write(card_data)
            card_part.replace(destination / "README.md")
            _sync_directory(destination)
        finally:
            card_part.unlink(missing_ok=True)
        receipt = {"stage": "pairwise-final-hf-staging-v1", "published": False, "settings": settings,
                   "dataset": "synthetic-rules" if synthetic else "mqm-scored",
                   "approved_input_sha256": chosen,
                   "rights_receipt_sha256": mqm_rights_approval,
                   "omitted_unverified_rights": omitted, "omitted_nontraining_split": split_omissions, "training": artifact,
                   "source_artifact_sha256": manifest["artifact"]["sha256"] if synthetic
                   else manifest["artifacts"]["triplets"]["sha256"],
                   "dataset_card_sha256": sha256(card_data).hexdigest()}
        _write_json(destination, "manifest.json", receipt)
        return receipt
    finally:
        part.unlink(missing_ok=True)
