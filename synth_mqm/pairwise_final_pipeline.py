"""Offline source append, Base approval and Hugging Face staging for the final run."""

import json
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .pairwise_final_base import normalize
from .pairwise_final_bundles import ORIGIN, long_bundle_policy, short_pairs
from .pairwise_final_cleaning import CLEANING_VERSION, cleaning_policy, cleaning_rows
from .pairwise_final_leakage import LEAKAGE_POLICY, leakage_graph
from .pairwise_mqm import _write_json
from .pairwise_mqm_cohort import _verified_rows
from .pairwise_negatives import (
    DIGEST,
    INTERNAL,
    Jsonl,
    StageError,
    _matches_jsonl,
    _prepare_out,
    _private_open,
    _sync_directory,
    encode,
    fingerprint,
)

IMPORT_CONTRACT = "reviewed-full-source-imports-v2"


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
        "base_cleaning": cleaning_policy(pipeline["base_cleaning"]),
        "source_import_contract": IMPORT_CONTRACT,
    }


def require_current_leakage_policy(receipt):
    if receipt.get("leakage_policy") != LEAKAGE_POLICY:
        raise StageError("obsolete leakage policy: rebuild the expanded Base in a fresh directory and approve it anew")


def _is_digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def _reviewed_imports(settings):
    from . import pairwise_global_voices as gv
    from . import pairwise_wikimedia as wm

    gs, ws = settings["global_voices"], settings["wikimedia_cx"]
    if not _is_digest(gs.get("review_sha256")) or not _is_digest(ws.get("inventory_pins_sha256")):
        raise StageError("Base promotion requires non-null exact source review SHA-256 pins")
    if (gs.keys() != {"cache_dir", "review_file", "review_sha256", "pairs", "max_groups_per_pair"}
            or ws.keys() != {"dump_dir", "index_file", "evidence_file", "inventory_pins_file", "inventory_pins_sha256"}):
        raise StageError("source settings differ from the approved full import contract")
    if gs["max_groups_per_pair"] is not None:
        raise StageError("Global Voices promotion must scan every selected group without a discovery cap")
    gv_review = json.loads(pinned_json(Path(gs["review_file"]), gs["review_sha256"]))
    pairs = tuple(gv.LINK_BYTES if gs["pairs"] is None else gs["pairs"])
    if not pairs or len(set(pairs)) != len(pairs) or any(pair not in gv.LINK_BYTES for pair in pairs):
        raise StageError("Global Voices review requires distinct pinned inventory lanes")
    codes = {code for pair in pairs for code in pair.split("-")}
    objects = ({f"raw/{code}.zip": gv.gv.RAW_BYTES[code] for code in codes}
               | {f"xml/{pair}.xml.gz": gv.LINK_BYTES[pair] for pair in pairs})
    if not all(_is_digest(gv_review["inputs"].get(name)) for name in objects):
        raise StageError("Global Voices review is missing exact input pins for configured inventory lanes")
    gv_inputs = {name: {"sha256": gv_review["inputs"][name], "bytes": size, "url": gv.gv.BASE + name}
                 for name, size in objects.items()}
    gv_lanes = {"-".join(gv.pair_order(tuple(gv.gv.LANGUAGES[code] for code in pair.split("-")))): pair
                for pair in pairs}
    wm_review = json.loads(pinned_json(Path(ws["inventory_pins_file"]), ws["inventory_pins_sha256"]))
    inventory = wm.parse_inventory(wm_review["release"], pinned_json(Path(ws["index_file"]), wm_review["index_sha256"]))
    if (wm_review["dumps"].keys() != inventory.sizes.keys()
            or not all(_is_digest(digest) for digest in wm_review["dumps"].values())
            or not _is_digest(wm_review["evidence_sha256"])):
        raise StageError("reviewed Wikimedia evidence and dump pins must cover the entire selected inventory")
    dump_pins = [wm.DumpPin(inventory.release, name, size, wm_review["dumps"][name])
                 for name, size in inventory.sizes.items()]
    wm_lanes = {"-".join(lane): name for lane, name in inventory.lane_files.items()}
    wm_inputs = {"release": inventory.release, "inventory_sha256": inventory.sha256,
                 "evidence_sha256": wm_review["evidence_sha256"], "lane_files": wm_lanes,
                 "dumps": {pin.name: {"sha256": pin.sha256, "size": pin.size, "url": pin.url} for pin in dump_pins}}
    contracts = {
        "global_voices": {"review_sha256": gs["review_sha256"], "inputs": gv_inputs, "lanes": gv_lanes,
                          "scan": {"schema_version": 1, "source": gv.SOURCE, "release": gv.gv.VERSION,
                                   "opus_inventory": gv.OPUS_INVENTORY, "rights_policy": gv.RIGHTS_POLICY,
                                   "lingua_policy": gv.LINGUA_POLICY,
                                   "opus_language_tags": {code: gv.gv.LANGUAGES[code] for code in codes},
                                   "input_limits": {"article_xml_bytes": gv.gv.MAX_ARTICLE_BYTES,
                                                    "link_xml_bytes": gv.gv.MAX_LINK_XML_BYTES,
                                                    "links_per_group": gv.gv.MAX_LINKS_PER_GROUP},
                                   "min_length": gv.MIN_LENGTH, "max_side_chars": gv.MAX_SIDE_CHARS,
                                   "max_groups_per_pair": None, "include_staged": False}},
        "wikimedia_cx": {"review_sha256": ws["inventory_pins_sha256"], "inputs": wm_inputs, "lanes": wm_lanes},
    }
    for name, contract in contracts.items():
        contract["contract_sha256"] = fingerprint([IMPORT_CONTRACT, name, settings[name], contract])
    return contracts, gv_review, (inventory, dump_pins, wm_review["evidence_sha256"])


def _global_voices(settings, protected, reviewed):
    from . import pairwise_global_voices as gv

    reviews = {
        key: gv.ExcerptReview(**(value | {"source": gv.Publication(**value["source"]),
                                         "target": gv.Publication(**value["target"])}))
        for key, value in reviewed["reviews"].items()
    }
    receipt = {}
    rows = gv.iter_candidates(Path(settings["cache_dir"]), receipt, pairs=settings["pairs"], fetch=False,
                              expected_sha256=reviewed["inputs"], reviews=reviews,
                              holdout_work_fingerprints=protected, max_groups_per_pair=settings["max_groups_per_pair"])
    return rows, lambda: receipt


def _wikimedia(settings, protected, scratch, reviewed):
    from . import pairwise_wikimedia as wm

    inventory, dump_pins, evidence_sha256 = reviewed
    directory = Path(settings["dump_dir"])
    dumps = [(directory / pin.name, pin) for pin in dump_pins]
    receipt = wm.Receipts()

    def rows():
        wm.private_workspace(scratch.parent, create=True)
        try:
            yield from wm.iter_candidates(inventory, dumps, Path(settings["evidence_file"]), evidence_sha256,
                                          scratch=scratch, receipts=receipt, protected_work_keys=protected)
        finally:
            scratch.parent.rmdir()

    return rows(), receipt.report


def _validate_import(name, stored, contract, *, retained, observed_lanes=None):
    def fail():
        raise StageError(f"{name} source receipt is stale, incomplete, or differs from the reviewed import contract")

    def count(value):
        return type(value) is int and value >= 0

    expected = {"rows", "sha256", "receipt", "review_sha256", "contract_sha256"}
    if retained:
        expected.update({"retained_rows", "retained_sha256"})
    if not isinstance(stored, dict) or stored.keys() != expected:
        fail()
    if any(stored[key] != contract[key] for key in ("review_sha256", "contract_sha256")):
        fail()
    imported, digest, receipt = stored["rows"], stored["sha256"], stored["receipt"]
    if (not count(imported) or not imported or not _is_digest(digest) or not isinstance(receipt, dict)
            or receipt.get("complete") is not True or not count(receipt.get("emitted_rows"))
            or receipt["emitted_rows"] != imported or receipt.get("emitted_sha256") != digest
            or receipt.get("inputs") != contract["inputs"]):
        fail()
    if retained and (not count(stored["retained_rows"]) or not 0 < stored["retained_rows"] <= imported
                     or not _is_digest(stored["retained_sha256"])
                     or stored["retained_rows"] == imported and stored["retained_sha256"] != digest):
        fail()
    lanes = receipt.get("pairs" if name == "global_voices" else "lanes")
    if (not isinstance(lanes, dict) or lanes.keys() != contract["lanes"].keys()
            or not all(isinstance(stats, dict) for stats in lanes.values())):
        fail()
    if name == "global_voices":
        if (receipt.get("full_scan") is not True or receipt.get("content_pins_verified") is not True
                or any(key not in receipt or type(receipt[key]) is not type(value) or receipt[key] != value
                       for key, value in contract["scan"].items())
                or any(stats.get("opus_pair") != contract["lanes"][lane] or "error" in stats
                       or stats.get("fully_scanned") is not True or stats.get("group_cap_truncated") is not False
                       or not count(stats.get("emitted")) for lane, stats in lanes.items())
                or sum(stats["emitted"] for stats in lanes.values()) != imported):
            fail()
        lane_counts = {lane: stats["emitted"] for lane, stats in lanes.items()}
    else:
        keys = [f"candidate_{tier}_{origin}" for tier in ("short", "medium", "long")
                for origin in ("native", "contiguous")]
        totals = receipt.get("counts")
        if (receipt.keys() != {"complete", "inputs", "counts", "lanes", "emitted_rows", "emitted_sha256"}
                or not isinstance(totals, dict)
                or not all(count(stats.get(key, 0)) for stats in [totals, *lanes.values()] for key in keys)
                or sum(totals.get(key, 0) for key in keys) != imported
                or any(totals.get(key, 0) != sum(stats.get(key, 0) for stats in lanes.values()) for key in keys)):
            fail()
        lane_counts = {lane: sum(stats.get(key, 0) for key in keys) for lane, stats in lanes.items()}
    if observed_lanes is not None and lane_counts != {lane: observed_lanes[lane] for lane in lanes}:
        fail()


class _RetainedImports:
    def __init__(self, sources):
        self.counts = Counter()
        self.digests = {name: sha256() for name in sources}

    def add(self, row):
        name = row["source"]
        if name not in self.digests or row["split"] != "train":
            raise StageError("expanded Base has a row outside its original, reviewed import, or bundle lineage")
        self.counts[name] += 1
        self.digests[name].update((encode(row) + "\n").encode("utf-8"))

    def receipt(self, name):
        return {"retained_rows": self.counts[name], "retained_sha256": self.digests[name].hexdigest()}


def _prepare_base_workspace(source, output):
    if (source.is_symlink() or output.is_symlink() or output.resolve().is_relative_to(source.resolve().parent)
            or source.resolve().is_relative_to(output.resolve())):
        raise StageError("cleaning workspace must be separate from the immutable original Base")
    _prepare_out(output)


def _reached_aliases(graph, target=None):
    digest, count = sha256(), 0

    def aliases():
        nonlocal count
        for alias in graph.reached_aliases():
            digest.update((alias + "\n").encode("ascii"))
            count += 1
            yield alias

    if target is not None:
        target.protect_aliases(aliases())
    else:
        for _ in aliases():
            pass
    return {"count": count, "sha256": digest.hexdigest()}


def _original_rows(source, pins, graph, candidates, seen):
    protected = 0
    for row in _verified_rows(source, pins):
        seen.add(row["id"])
        is_protected = row["split"] != "train"
        protected += is_protected
        graph.add(row, allow_blank=not is_protected)
        candidates.add(row)
    return protected


def cleaning_plan(source, output, pipeline):
    _prepare_base_workspace(source, output)
    if any(output.iterdir()):
        raise StageError("use a fresh, empty directory for the diagnostic Base cleaning plan")
    part = output / f".cleaning-{uuid4().hex}.part"
    policy = cleaning_policy(pipeline["base_cleaning"])
    inventory = pipeline["holdout_inventory"]
    reviewed_inventory = inventory["sha256"] is not None
    try:
        with ExitStack() as stack:
            audit = Jsonl(stack, part)
            graph = stack.enter_context(leakage_graph(output))
            candidates = stack.enter_context(cleaning_rows(output))
            holdouts = graph.add_inventory(inventory) if reviewed_inventory else {
                "sha256": None, "rows_by_scope": {},
            }
            protected = _original_rows(source, pipeline["original_base"], graph, candidates, set())
            holdouts |= graph.report() | {"protected_original_rows": protected, "reached_aliases": _reached_aliases(graph)}
            report = candidates.clean(graph, audit, verified_external=reviewed_inventory)
            reasons = audit.publish(output, "cleaning-reasons")
        result = {"stage": CLEANING_VERSION, "kind": "original-base-diagnostic", "promotable": False,
                  "release_status": INTERNAL, "original_base": pipeline["original_base"],
                  "policy": policy, "leakage_policy": LEAKAGE_POLICY, "holdouts": holdouts,
                  "cleaning": report | {"reasons": reasons}}
        _write_json(output, "cleaning-plan.json", result)
        return result
    finally:
        part.unlink(missing_ok=True)


def append_base(source, output, pipeline):
    _prepare_base_workspace(source, output)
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
    settings = policy["source_imports"]
    contracts, gv_review, wm_review = _reviewed_imports(settings)
    base_pins = policy["original_base"]
    seen, counts = set(), Counter()
    part = output / f".append-{uuid4().hex}.part"
    reasons_part = output / f".cleaning-{uuid4().hex}.part"
    try:
        with ExitStack() as stack:
            candidates = stack.enter_context(cleaning_rows(output))
            graph = stack.enter_context(leakage_graph(output))
            holdouts = graph.add_inventory(policy["holdout_inventory"])
            original_holdout_rows = _original_rows(source, base_pins, graph, candidates, seen)
            receipts = {}
            for name, stream in (
                ("global_voices", lambda: _global_voices(settings["global_voices"], (), gv_review)),
                ("wikimedia_cx", lambda: _wikimedia(settings["wikimedia_cx"], (),
                                                     output / f".wikimedia-{uuid4().hex}" / "import", wm_review)),
            ):
                rows, report = stream()
                stack.callback(rows.close)
                imported, digest, observed_lanes = 0, sha256(), Counter()
                for row in rows:
                    if (row["source"] != name or row["split"] != "train" or row["id"] in seen or row["origin"] == ORIGIN
                            or row["pair"] not in contracts[name]["lanes"]):
                        raise StageError("source append would replace a row or add an unexpected source, split, or lane")
                    normalize(row)  # Verify exact directed roles and lane before publication.
                    graph.add(row, appended=True, allow_blank=True)
                    candidates.add(row, appended=True)
                    seen.add(row["id"])
                    digest.update((encode(row) + "\n").encode("utf-8"))
                    imported += 1
                    observed_lanes[row["pair"]] += 1
                receipts[name] = {"rows": imported, "sha256": digest.hexdigest(), "receipt": report(),
                                  **{key: contracts[name][key] for key in ("review_sha256", "contract_sha256")}}
                _validate_import(name, receipts[name], contracts[name], retained=False, observed_lanes=observed_lanes)
            input_overlap = graph.report()
            if input_overlap["appended_holdout_suspect_count"]:
                _write_json(output, "append-blocked.json", {"reason": "work_or_content_holdout_overlap",
                                                          "leakage_policy": LEAKAGE_POLICY,
                                                          "holdouts": holdouts | input_overlap})
                raise StageError("source append would overlap reviewed holdouts; inspect the private suspect receipt")
            audit = Jsonl(stack, reasons_part)
            cleaning = candidates.clean(graph, audit, verified_external=True)
            final_graph = stack.enter_context(leakage_graph(output))
            if final_graph.add_inventory(policy["holdout_inventory"]) != holdouts:
                raise StageError("final holdout inventory differs from the verified input inventory")
            # Carry exact closure through excluded bridge rows into the final graph.
            reached_aliases = _reached_aliases(graph, final_graph)
            writer = Jsonl(stack, part)
            eligible = stack.enter_context(short_pairs(output, bundle_policy["max_per_source"]))
            retained_imports = _RetainedImports(receipts)
            for row, appended in candidates.retained():
                final_graph.add(row, appended=appended)
                eligible.add(row)
                counts[row["source"]] += 1
                if appended:
                    retained_imports.add(row)
                writer.write(row)
            for name, receipt in receipts.items():
                retained = retained_imports.receipt(name)
                if not retained["retained_rows"]:
                    raise StageError(f"{name} import has no eligible rows after Base cleaning")
                receipt.update(retained)
            bundle_counts = Counter()
            for row in eligible.bundles():
                if row["id"] in seen:
                    raise StageError("independent long bundle would replace an approved pair")
                seen.add(row["id"])
                final_graph.add(row, appended=True)
                writer.write(row)
                bundle_counts[row["source"]] += 1
            counts.update(bundle_counts)
            holdouts |= final_graph.report() | {"protected_original_rows": original_holdout_rows,
                                               "input_overlap": input_overlap, "reached_aliases": reached_aliases}
            if holdouts["appended_holdout_suspect_count"] or holdouts["original_train_holdout_suspect_count"]:
                _write_json(output, "append-blocked.json", {"reason": "work_or_content_holdout_overlap",
                                                          "leakage_policy": LEAKAGE_POLICY, "holdouts": holdouts})
                raise StageError("source append would overlap reviewed holdouts; inspect the private suspect receipt")
            artifact = writer.publish(output, "pairs")
            cleaning |= {"policy": policy["base_cleaning"], "reasons": audit.publish(output, "cleaning-reasons")}
        manifest = {"stage": "clean_merge", "schema_version": 2, "release_status": INTERNAL, "output": artifact,
                    "original_base": base_pins, "append_policy_sha256": identity,
                    "leakage_policy": LEAKAGE_POLICY, "base_cleaning": cleaning,
                    "rows_by_source": dict(counts), "source_imports": receipts, "holdouts": holdouts,
                    "source_imports_sha256": fingerprint(receipts),
                    "long_bundles": {"policy": bundle_policy, "rows_by_source": dict(bundle_counts)}}
        _write_json(output, "manifest.json", manifest)
        return manifest
    finally:
        part.unlink(missing_ok=True)
        reasons_part.unlink(missing_ok=True)


def approve_base(base, digest, pipeline, *, verify_rows=True):
    manifest = json.loads(pinned_json(base, digest))
    require_current_leakage_policy(manifest)
    policy = _append_policy(pipeline)
    contracts, _, _ = _reviewed_imports(policy["source_imports"])
    imports = manifest.get("source_imports")
    cleaning = manifest.get("base_cleaning", {})
    holdouts = manifest.get("holdouts", {})
    if (manifest.get("original_base") != pipeline["original_base"]
            or not isinstance(imports, dict) or imports.keys() != contracts.keys()
            or holdouts.get("appended_holdout_suspect_count") != 0
            or holdouts.get("original_train_holdout_suspect_count") != 0
            or holdouts.get("sha256") != policy["holdout_inventory"]["sha256"]
            or set(holdouts.get("rows_by_scope", {})) != set(policy["holdout_inventory"]["required_scopes"])
            or manifest.get("long_bundles", {}).get("policy") != policy["long_bundle_policy"]
            or manifest.get("append_policy_sha256") != fingerprint(policy)):
        raise StageError("reviewed Base must be the expanded output of this exact import configuration")
    for name, contract in contracts.items():
        _validate_import(name, imports[name], contract, retained=True)
    imports_sha = fingerprint(imports)
    if manifest.get("source_imports_sha256") != imports_sha:
        raise StageError("Base source receipts differ from the manifest's source import SHA-256")
    if (cleaning.get("policy") != policy["base_cleaning"] or cleaning.get("verified_external_holdouts") is not True
            or holdouts.get("input_overlap", {}).get("appended_holdout_suspect_count") != 0
            or holdouts["input_overlap"].get("original_train_holdout_suspect_count")
            != cleaning.get("counts", {}).get("holdout_quarantined", 0)
            or "reached_aliases" not in holdouts):
        raise StageError("obsolete Base cleaning or holdout receipt: rebuild in a fresh directory and approve anew")
    reasons = cleaning.get("reasons", {})
    reason_sha = reasons.get("sha256")
    reason_path = base.parent / f"cleaning-reasons-{reason_sha}.jsonl"
    if (not isinstance(reason_sha, str) or not DIGEST.fullmatch(reason_sha)
            or reasons.get("file") != reason_path.name or not reason_path.is_file()
            or not _matches_jsonl(reason_path, reasons)):
        raise StageError("private Base cleaning reasons differ from the approved receipt")
    pins = output_pins(manifest, digest)
    if verify_rows:
        original = Path(pipeline["paths"]["original_manifest"])
        original_ids = {row["id"] for row in _verified_rows(original, policy["original_base"])}
        actual = _RetainedImports(imports)
        for row in _verified_rows(base, pins):
            # Bundle origin is reserved at import time; only non-original leaves count.
            if row["id"] not in original_ids and row["origin"] != ORIGIN:
                actual.add(row)
        for name, source in imports.items():
            if any(source[key] != value for key, value in actual.receipt(name).items()):
                raise StageError(f"{name} retained import rows do not match the verified expanded Base")
    return {"base": pins, "base_cleaning_sha256": fingerprint(cleaning), "holdouts_sha256": fingerprint(holdouts),
            "source_imports_sha256": imports_sha}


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
